# Modern Transformer Upgrades — AI Engineering Interview Guide

Use this guide for spoken practice. Give the first paragraph in 30–60 seconds; expand only when the interviewer probes.

The questions reflect recurring Transformer and LLM-system themes in the [Machine Learning Interviews Book](https://huyenchip.com/ml-interviews-book/), [Deep Learning Interviews](https://arxiv.org/abs/2201.00650), and current AI-engineering interview guides. Technical claims are tied to papers or framework documentation.

Companion material: [module guide](README.md) · [notes](modern-transformer-upgrades-notes.md) · [notebook](modern-transformer-upgrades-lab.ipynb)

## Answer framework: **Purpose → Mechanism → Tradeoff → Production check**

1. State what problem the component solves.
2. Trace the tensor operation or data flow.
3. Name the quality, memory, or latency tradeoff.
4. Mention one implementation check.

---

## Q1. Explain self-attention in one minute.

**Technical answer — say this:** Given token representations `X ∈ R^(T×d_model)`, learned projections create queries, keys, and values. Scores are `QKᵀ / sqrt(d_head)`, invalid future positions are masked, softmax converts scores to weights, and the output is `softmax(scores)V`. Queries express what each token needs, keys advertise what each token contains, and values carry the information to mix. The scaling prevents dot-product variance from growing with head width and saturating softmax ([Attention Is All You Need](https://arxiv.org/abs/1706.03762)).

**High-recall intuition:** **Q asks, K matches, V answers.**

**Desi example:** A customer asks for “less-spicy paneer” (query). Menu tags such as veg, paneer, and spice level are keys. The actual dish details are values. Similar tags receive more attention weight.

**Likely follow-up:** What are the shapes for `B,H,T,D`? `Q,K,V` are usually `[B,H,T,D]`; scores are `[B,H,T,T]`; the weighted result returns to `[B,H,T,D]`.

## Q2. Why use multiple attention heads instead of one large head?

**Technical answer — say this:** Multi-head attention splits the representation into subspaces, runs separate attention maps, concatenates their outputs, and projects them back. Different heads can learn different relations—local syntax, long-range references, copying, or positional patterns. With fixed `d_model`, more heads do not automatically mean more projection parameters; they reduce `d_head`. Too many tiny heads can reduce per-head capacity and add kernel overhead.

**High-recall intuition:** One committee can inspect several aspects at once; one giant judge produces only one attention map.

**Desi example:** For a cricket selection, one scout watches technique, another fitness, another spin performance. Their reports are combined; merely adding scouts with no distinct expertise does not guarantee a better team.

**Likely follow-up:** Are heads guaranteed to specialize? No. Specialization is learned, some heads can be redundant, and head count remains a measured design choice.

## Q3. How does a causal mask work, and where is it applied?

**Technical answer — say this:** In autoregressive attention, position `t` may attend only to positions `≤ t`. Before softmax, logits for future keys are set to negative infinity, so their probabilities become zero. Masking after softmax is wrong unless probabilities are renormalized. During training all positions can still be computed in parallel because the triangular dependency is represented by the mask.

**High-recall intuition:** **Hide first, normalize second.**

**Desi example:** In an exam hall, a student may use earlier rough-work lines but cannot peek at answers written later. The invigilator blocks future pages before marks are distributed.

**Likely follow-up:** Why is inference still sequential? The next token does not exist until the current token is sampled, even though attention within one decode step is parallelized.

## Q4. Pre-norm versus post-norm: what changed and why?

**Technical answer — say this:** A post-norm block applies normalization after adding the residual: `x = Norm(x + F(x))`. A pre-norm block feeds normalized input to the sublayer: `x = x + F(Norm(x))`. Pre-norm leaves a cleaner identity path for gradients and is generally easier to train deeply, while post-norm can require more careful warmup or stabilization. Exact final quality is empirical, so “pre-norm always wins” is too strong.

**High-recall intuition:** Pre-norm keeps an open service lane through every block.

**Desi example:** On a toll highway, the original traffic can keep flowing through the residual lane while a normalized copy visits the service road. If every car must pass a checkpoint after merging, disturbances can compound across many tolls.

**Likely follow-up:** Why retain a final norm in a pre-norm model? Residual-stream scale can drift across layers; the final norm presents a controlled scale to the output head.

## Q5. RMSNorm versus LayerNorm: what is the difference?

**Technical answer — say this:** LayerNorm centers and scales activations using their mean and variance. RMSNorm scales by root-mean-square magnitude without subtracting the mean: `x / sqrt(mean(x²)+eps)`, followed by a learned gain. It removes the re-centering operation and is computationally simpler; the original paper found comparable performance in several settings ([RMSNorm](https://proceedings.neurips.cc/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html)). Modern LLMs often combine RMSNorm with pre-norm blocks, but that is an architectural choice, not a universal law.

**High-recall intuition:** LayerNorm fixes both the class average and spread; RMSNorm controls only overall loudness.

**Desi example:** LayerNorm adjusts a dhol group's average beat and volume variation. RMSNorm simply brings the whole group to a safe loudness while keeping its natural centre.

**Likely follow-up:** What prevents division by zero? A small `eps` inside the square root, computed in adequate precision.

## Q6. How does rotary positional embedding (RoPE) encode position?

**Technical answer — say this:** RoPE groups query and key dimensions into pairs and rotates each pair by a position-dependent angle. The dot product between a rotated query at position `m` and key at `n` depends on their relative offset `m−n`, injecting relative-position structure without adding a position vector to the residual stream ([RoFormer](https://arxiv.org/abs/2104.09864)). Frequencies vary across dimension pairs so the representation covers multiple positional scales.

**High-recall intuition:** Tokens wear clock hands; attention compares the angle between clocks.

**Desi example:** Two railway stations can each stamp a train timetable with a clock angle. Comparing the stamps reveals how far apart the stops are, not merely their absolute station numbers.

**Likely follow-up:** Does RoPE guarantee unlimited context extrapolation? No. Performance beyond the trained length can degrade; scaling or interpolation methods must be evaluated.

## Q7. Why is RoPE applied to queries and keys but usually not values?

**Technical answer — say this:** Position should influence the compatibility score that decides *where* to read, so rotations are applied to Q and K before their dot product. Values are the content being aggregated. Rotating V would inject position-dependent transformations into the retrieved content and is unnecessary for RoPE's relative-position identity.

**High-recall intuition:** Put location on the address labels, not inside the parcel.

**Desi example:** A courier matches pickup and delivery addresses using their location codes. The biryani inside the dabba should not rotate merely because it travelled from a different lane.

**Likely follow-up:** At what stage is RoPE applied? After Q/K projection and head reshaping, before attention-score computation and cache storage.

## Q8. Compare multi-head attention, multi-query attention, and grouped-query attention.

**Technical answer — say this:** MHA gives every query head its own K and V heads. MQA shares one K/V head across all query heads, greatly reducing the KV cache but potentially constraining quality. GQA uses fewer K/V heads than query heads, with groups of query heads sharing each K/V head, creating a quality–memory compromise. GQA was designed for decode speed near MQA with quality closer to MHA ([GQA paper](https://arxiv.org/abs/2305.13245)).

**High-recall intuition:** MHA: private notebooks. MQA: one public notebook. GQA: one notebook per study group.

**Desi example:** In a joint family, every person keeping a separate ration ledger is expensive; one ledger for the entire family is cheap but crowded. One ledger per household floor is GQA.

**Likely follow-up:** What must divide what? `num_query_heads` should normally be divisible by `num_kv_heads`, and each KV head is repeated or broadcast over its query group.

## Q9. What is the KV cache, and why is it important?

**Technical answer — say this:** During autoregressive decoding, past tokens' keys and values do not change. A KV cache stores them per layer so each new token computes only its new Q, K, and V and attends to cached history. This avoids recomputing the whole prefix, trading memory for latency. Approximate element count is `2 × layers × batch × sequence × kv_heads × head_dim`; multiply by bytes per element for memory. GQA reduces this term through fewer KV heads.

**High-recall intuition:** Remember previous orders instead of asking the whole table again after every new item.

**Desi example:** A dosa waiter writes the family's existing order once. When someone adds chai, the waiter consults the slip rather than retaking every order from the beginning.

**Likely follow-up:** Is decode attention now constant time? No. Projection reuse improves greatly, but the new query still scores an increasingly long cached sequence unless a different attention scheme is used.

## Q10. What is SwiGLU, and why can it outperform a plain ReLU/GELU FFN?

**Technical answer — say this:** A SwiGLU feed-forward layer forms two input projections, gates one branch with a SiLU/Swish-transformed branch, multiplies them elementwise, then projects back: roughly `W_down(SiLU(W_gate x) ⊙ W_up x)`. The learned multiplicative gate controls which features pass and permits richer interactions than a single activation branch. Gated variants showed strong Transformer results ([GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)); LLaMA is a prominent modern combination of SwiGLU, RMSNorm, and RoPE ([LLaMA](https://arxiv.org/abs/2302.13971)).

**High-recall intuition:** One branch prepares the food; the other decides how much reaches each plate.

**Desi example:** A chai stall has tea in one vessel and a tap controlled by expected demand. The gate can pass strong tea for one feature and almost shut another off.

**Likely follow-up:** Why reduce hidden width when comparing with a plain FFN? SwiGLU has three major matrices instead of two, so equal width would inflate its parameter count and compute.

## Q11. How do you compare a SwiGLU FFN fairly with a standard FFN?

**Technical answer — say this:** Ignore biases for a quick count. A standard FFN with hidden width `m` has about `2dm` parameters: up and down projections. SwiGLU has about `3dm`: gate, up, and down. To match parameters, use `m_swiglu ≈ (2/3)m_standard`, then round for hardware-friendly alignment. A fair benchmark also matches training tokens, optimizer, batch, precision, and reports actual FLOPs and latency—not parameter count alone.

**High-recall intuition:** Compare thalis at the same price, not the same number of bowls.

**Desi example:** A three-counter dosa kitchen cannot be compared to a two-counter kitchen by giving both counters the same size and then calling the larger kitchen better.

**Likely follow-up:** Why round widths to multiples such as 64 or 256? Aligned dimensions can use accelerator kernels more efficiently.

## Q12. Trace the shapes through one modern Transformer block.

**Technical answer — say this:** Start with residual `x:[B,T,d]`. Normalize without changing shape. Project Q to `[B,Hq,T,D]` and K/V to `[B,Hkv,T,D]`; apply RoPE to Q/K. Attention returns `[B,Hq,T,D]`, then heads are concatenated and output-projected to `[B,T,d]` before the residual add. The second norm keeps `[B,T,d]`; SwiGLU expands to two `[B,T,m]` branches, gates them elementwise, projects back to `[B,T,d]`, and adds the second residual.

**High-recall intuition:** Every residual junction must receive the same road width `d`.

**Desi example:** Passengers split from one railway platform into several coaches, interact inside coaches, then regroup on a platform of the original width before the next connection.

**Likely follow-up:** Where do most shape bugs occur? Head splitting/transposing, KV-head expansion for GQA, mask broadcasting, and flattening a non-contiguous tensor.

## Q13. What are the main complexity and bottleneck differences between training and decoding?

**Technical answer — say this:** Full causal training over sequence length `T` computes a `T×T` attention matrix per head, so attention arithmetic and score memory are quadratic in `T`, although all positions run in parallel. Cached decoding processes one new position at a time: each step attends over the current prefix, making the full generation still roughly quadratic in generated length but often dominated by memory bandwidth and KV-cache movement. Optimized scaled-dot-product attention can avoid materializing the full score matrix and choose fused kernels ([PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)).

**High-recall intuition:** Training checks the whole classroom seating chart at once; decoding adds one student at a time but repeatedly scans the growing row.

**Desi example:** Planning all pairwise connections on a Mumbai local map is expensive upfront. Adding one new station consults all earlier stops, which is smaller per step but repeats sequentially.

**Likely follow-up:** Why can a theoretically smaller model still be slower? Kernel quality, memory layout, batch size, precision, and hardware utilization can dominate parameter count.

## Q14. What can go wrong when implementing GQA or RoPE in production?

**Technical answer — say this:** For GQA, logically repeating K/V heads can accidentally allocate memory and erase the cache benefit; use broadcasting or a kernel with native GQA support. Check divisibility and head ordering. For RoPE, common bugs are rotating the wrong dimension pairs, mixing layouts, caching pre- versus post-rotation inconsistently, using wrong position offsets during cached decoding, or extrapolating far beyond trained context. PyTorch SDPA's GQA path also documents backend and constraint caveats ([SDPA reference](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)).

**High-recall intuition:** A clever floor plan saves nothing if you photocopy every shared ledger for every person.

**Desi example:** A housing society may declare one register per building, but if each flat secretly keeps a full photocopy, paper cost returns to MHA levels.

**Likely follow-up:** What tests would you write? Shape assertions, equivalence to explicit repetition on a tiny tensor, single-token versus full-sequence logits, cache/no-cache equivalence, and memory benchmarks.

## Q15. If you had to modernize a 2017-style Transformer, what would you change first?

**Technical answer — say this:** I would start from constraints. For stable deep training, test pre-norm and often RMSNorm. For positional handling, use RoPE with a context-length strategy. For FFN quality per parameter, test SwiGLU with width adjusted fairly. For low-latency serving, use GQA and a correct KV cache. Then benchmark quality, tokens/sec, peak memory, and end-to-end decode latency under the target workload. These upgrades interact, so an ablation—not fashion—is the evidence.

**High-recall intuition:** Architecture is a thali: each item solves a different hunger, and the kitchen budget decides the combination.

**Desi example:** A railway upgrade may need stronger tracks for stability, better clocks for position, shared reservation ledgers for memory, and smarter gates for flow. Buying all four without measuring passenger time is not engineering.

**Likely follow-up:** Give one ablation plan. Hold data, tokenizer, optimizer, steps, seeds, and parameter/FLOP budget constant; introduce one component at a time and report both validation quality and system metrics.

---

## 90-second rapid recall

| Component | One-line memory hook | Main tradeoff/check |
|---|---|---|
| Attention | Q asks, K matches, V answers | Mask before softmax |
| Pre-norm | Clean residual highway | Keep final norm |
| RMSNorm | Control magnitude, not mean | Stable `eps` and precision |
| RoPE | Position as rotating clocks | Cache offsets and context extrapolation |
| GQA | Shared KV notebooks by group | `Hq % Hkv == 0` |
| KV cache | Remember past K/V | Lower recompute, higher memory |
| SwiGLU | Content branch × gate branch | Three matrices; match budget fairly |

## Whiteboard drills

1. Trace `[B,T,d]` through Q/K/V, GQA grouping, attention, and the residual add.
2. Derive the KV-cache bytes for a supplied layer count, context, precision, and KV-head count.
3. Explain why `m_swiglu ≈ 2m_standard/3` for equal parameter count.
4. Sketch a causal mask for `T=4` and explain why masking occurs before softmax.
5. Design a cache/no-cache equivalence test for RoPE positions.

## Final interview rule

Do not answer with “modern models use it.” Say **what problem it solves, how the tensor flow changes, what it costs, and how you would verify it**.

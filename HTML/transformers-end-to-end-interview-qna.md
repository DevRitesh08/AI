# Transformers End to End — AI Engineering Interview Guide

Use this for spoken practice after reading the [end-to-end notes](transformers-end-to-end-notes.md). The questions reflect recurring Transformer themes in the [Machine Learning Interviews Book](https://huyenchip.com/ml-interviews-book/) and [Deep Learning Interviews](https://arxiv.org/abs/2201.00650); technical details are grounded in primary papers and official framework documentation.

## Answer pattern: **Purpose → Mechanism → Shape → Tradeoff**

Start with the problem being solved. Explain the data flow. State one useful shape. End with a limitation or production check.

---

## Q1. Explain the complete Transformer language-model pipeline.

**Technical answer:** Raw text is tokenized into IDs `[B,T]`. An embedding lookup produces `[B,T,D]`, and a position method injects order. Repeated Transformer blocks use self-attention to communicate across positions and an FFN to transform each position; residual connections and normalization stabilize depth. A final projection creates logits `[B,T,V]`. Training compares shifted targets with these logits; generation samples one token and repeats.

**Layman's answer:** The model first turns text into kitchen item codes, expands each code into a recipe card, writes where it appeared in the order, lets every card consult relevant cards, and finally chooses the most likely next menu item.

**Desi example:** `UPI payment pending` becomes token IDs, then vectors. Attention connects `payment` with `pending`; the final head may assign high probability to `since`, `for`, or a number depending on context.

**Likely follow-up:** Where does context dependence appear? Input embeddings are starting vectors; repeated attention and FFN blocks produce contextual hidden states.

## Q2. Why use subword tokenization instead of characters or whole words?

**Technical answer:** Characters or bytes provide broad coverage but create long sequences. Whole words shorten sequences but require a huge vocabulary and handle rare forms badly. Subwords keep common patterns compact while decomposing rare strings into reusable pieces. BPE learns merges from pair frequency; byte-level coverage or fallback—not BPE alone—prevents unknown inputs ([subword NMT](https://arxiv.org/abs/1508.07909)).

**Layman's answer:** Do not spell every dish letter by letter, and do not require a separate menu entry for every possible spelling. Reuse meaningful-sized pieces.

**Desi example:** `chaiwala`, `doodhwala`, and `rickshawwala` may share a reusable `wala`-like piece if corpus statistics support it, while a rare name can split further.

**Likely follow-up:** What system metric changes with the tokenizer? Tokens per document, context usage, embedding/output-head parameters, latency, and language coverage.

## Q3. Why can tokenization affect arithmetic and multilingual performance?

**Technical answer:** The tokenizer determines sequence length and which regularities are explicit. Numbers may split inconsistently, so digit-level operations require learning across different token patterns. Lower-resource scripts or code-mixed text can require more tokens for the same content, increasing compute and reducing effective context. These effects contribute to performance differences but do not alone determine reasoning ability.

**Layman's answer:** If one student sees `10000` as one object and another sees `1 + 00 + 00`, they must learn different routes to the same number.

**Desi example:** The same sentence written in English, Devanagari, or Romanized Hindi can consume different token counts even when it expresses the same chai order.

**Likely follow-up:** Can you compare perplexity across different tokenizers? Not cleanly, because the prediction units and sequence lengths differ.

## Q4. What is an embedding, and why not feed token IDs directly?

**Technical answer:** A token ID is a categorical index. Treating it as a scalar would invent false ordering and distance. An embedding table `E∈R^(V×D)` maps each ID to a learned dense vector. The output is `[B,T,D]`, and rows used in training receive gradients. Related usage patterns can produce useful geometry, but the input embedding is still context-free.

**Layman's answer:** A railway booking number only locates the passenger record; its numerical size says nothing about the passenger. The embedding is the full record.

**Desi example:** UPI category ID `47` is only an address. Its vector can learn features related to refunds, merchants, delays, and payment contexts.

**Likely follow-up:** What is weight tying? Reuse the embedding matrix for the final vocabulary projection, saving parameters and linking input/output representations.

## Q5. Why do Transformers require position information?

**Technical answer:** Content-only self-attention is permutation-equivariant: permuting input tokens permutes corresponding outputs. It has no separate signal for order. Position can be added through learned or sinusoidal embeddings, relative biases, RoPE rotations, or ALiBi score biases. The method must also remain correct under cached decoding offsets ([original Transformer](https://arxiv.org/abs/1706.03762)).

**Layman's answer:** A passenger name without coach and berth numbers does not tell you where the passenger belongs.

**Desi example:** `dog bites man` and `man bites dog` use the same words but reverse who did what. Position carries that difference.

**Likely follow-up:** Do sinusoidal encodings guarantee unlimited extrapolation? No. The function extends, but learned behavior outside the training range can still fail.

## Q6. Explain Q, K, and V without jargon.

**Technical answer:** Learned projections create three views of every hidden state. Q represents the features a position seeks, K represents features against which it can be matched, and V contains the information returned. `QKᵀ` creates query-specific compatibility scores; normalized weights mix V. Separating these roles lets the model learn retrieval criteria different from returned content.

**Layman's answer:** **Q asks, K matches, V answers.**

**Desi example:** At a UPI help desk, the complaint is Q, searchable ticket labels are K, and the actual case details and resolution are V.

**Likely follow-up:** Why not use X directly for all three? Separate projections learn different spaces for searching, indexing, and content.

## Q7. Walk through scaled dot-product attention.

**Technical answer:** For each head, compute `S=QKᵀ/sqrt(d_h)`, add masks, apply row-wise softmax, then compute `A=softmax(S+M)V`. With Q/K/V shaped `[B,H,T,Dh]`, scores are `[B,H,T,T]` and output returns to `[B,H,T,Dh]`. Scaling controls logit variance; softmax makes a normalized mixture; multiplication by V retrieves content ([Attention Is All You Need](https://arxiv.org/abs/1706.03762)).

**Layman's answer:** Score every candidate, disqualify illegal candidates, convert scores into shares totaling 100%, then blend their contributions using those shares.

**Desi example:** A cricket selector scores players, removes ineligible players, normalizes the remaining scores, and combines their reports into a team recommendation.

**Likely follow-up:** What does a score-matrix row mean? One query position's compatibility with every key position.

## Q8. Why divide attention logits by `sqrt(d_h)`?

**Technical answer:** With roughly independent unit-variance Q/K components, a dot product sums `d_h` products, so its variance grows with `d_h`. Large-magnitude logits make softmax extremely peaked and gradients small. Division by `sqrt(d_h)` normalizes the scale approximately across head widths.

**Layman's answer:** A 100-question exam naturally produces bigger raw totals than a 10-question exam; scale marks before comparing confidence.

**Desi example:** Comparing cricket scores from a 20-over and a 50-over match needs normalization; raw totals alone exaggerate the longer format.

**Likely follow-up:** Why not divide by `d_h`? Standard-deviation scale grows as `sqrt(d_h)`, not `d_h`, under the usual variance assumption.

## Q9. How does a causal mask work, and why apply it before softmax?

**Technical answer:** For autoregressive modeling, query position `t` may read keys only at positions `≤t`. Future logits receive negative infinity or a sufficiently negative value before softmax, producing zero probability after normalization. Masking after softmax would remove probability mass without correctly renormalizing. Padding and causal masks solve different problems.

**Layman's answer:** Hide future answers before distributing marks.

**Desi example:** A railway reservation chart may show allocations printed so far, but the clerk cannot consult rows that will only be generated tomorrow.

**Likely follow-up:** If generation is causal, how is training parallel? The triangular mask encodes dependencies while matrix operations compute all training positions together.

## Q10. Why use multiple attention heads?

**Technical answer:** Each head has learned Q/K/V projections and therefore a distinct matching space. Heads can capture different local, positional, syntactic, or copying patterns. At fixed model width `D`, `Dh=D/H`; increasing head count shrinks each head and does not automatically increase projection parameters. Some heads can be redundant.

**Layman's answer:** Use several scouts who inspect different aspects, then combine their reports.

**Desi example:** A cricket panel checks technique, fitness, fielding, and spin performance separately. Twenty scouts with tiny notebooks are not automatically better than eight capable scouts.

**Likely follow-up:** Are roles assigned to heads? No. Any specialization emerges through training.

## Q11. Trace shapes through multi-head attention.

**Technical answer:** Begin with `X:[B,T,D]`. Project to Q/K/V, reshape each to `[B,H,T,Dh]`, and form `[B,H,T,T]` scores. Multiplication by V returns `[B,H,T,Dh]`. Transpose and merge to `[B,T,D]`, then apply the output projection. Residual addition requires the final dimension to return to `D`.

**Layman's answer:** Split one highway into H lanes, let each lane process its traffic, then merge back to the original road width.

**Desi example:** Passengers split from one platform into multiple coaches and regroup on a platform of the same width before the next train.

**Likely follow-up:** Where do bugs happen? Head transpose order, non-contiguous reshaping, mask broadcasting, and incorrect GQA head expansion.

## Q12. What else is inside a Transformer block besides attention?

**Technical answer:** A block includes attention, a position-wise FFN, residual connections, and normalization; dropout may be used during training. Attention communicates across tokens. The FFN performs nonlinear feature transformation independently at each token. Residuals preserve an identity path, and norms control activation scale. Modern decoder-only models commonly use pre-norm variants.

**Layman's answer:** Attention is the society meeting; the FFN is each resident privately thinking; residuals preserve the original notebook; normalization keeps everyone at a workable volume.

**Desi example:** After neighbours share water-supply updates, each family decides its own plan without losing the notes it brought into the meeting.

**Likely follow-up:** Why does the FFN expand and contract dimensions? The wider hidden space supports richer nonlinear feature combinations before returning to residual width.

## Q13. Compare an encoder, decoder, and decoder-only model.

**Technical answer:** An encoder uses bidirectional self-attention to contextualize a complete input. An autoregressive decoder uses causal self-attention and, in encoder–decoder models, cross-attention over encoder outputs. A decoder-only language model stacks causal blocks and predicts the next token from a single stream. The architecture choice follows the task: understanding, conditional sequence generation, or open-ended continuation.

**Layman's answer:** An encoder may read the entire exam passage; a decoder writes answers left to right; encoder–decoder translation lets the writer repeatedly consult the fully read passage.

**Desi example:** For Hindi-to-English translation, the encoder reads the Hindi sentence; the decoder writes English while consulting it. A chat LLM commonly treats prompt and response as one causal stream.

**Likely follow-up:** Is BERT decoder-only? No. BERT is an encoder-style bidirectional model; GPT-style models are decoder-only causal models.

## Q14. Training versus generation: why is one parallel and the other sequential?

**Technical answer:** Training knows the full target sequence, so shifted inputs/targets and a causal mask allow all positions to compute losses simultaneously through teacher forcing. Generation does not know the next token until it is selected, so positions must be created sequentially. Computation inside one decode step remains parallel across heads and matrix dimensions.

**Layman's answer:** A teacher can grade all known answer positions together; a storyteller must choose the next line before writing the following one.

**Desi example:** Recorded cricket commentary can be analyzed across the whole match at once. Live commentary must wait for the next ball.

**Likely follow-up:** What is exposure bias? Training conditions on true previous tokens; generation conditions on its own sampled history, so mistakes can alter later inputs.

## Q15. What is a KV cache, and why is it valid?

**Technical answer:** In causal decoding, future tokens cannot alter earlier hidden states at a given layer. Therefore previous K/V tensors can be stored and reused. Each step computes the new token's Q/K/V, attends its Q over cached plus new K/V, and appends the new K/V. Approximate elements are `2×L×B×T×Hkv×Dh`. This trades memory for lower recomputation.

**Layman's answer:** The waiter keeps the family's existing order slip and only adds the new item.

**Desi example:** When one cousin orders lassi, the waiter does not ask all 20 relatives to repeat every dosa and chai order.

**Likely follow-up:** Why not cache Q? Past queries are not needed to compute the new token's output; the new query reads past keys and values.

## Q16. Why is the first token slower than later tokens?

**Technical answer:** Prefill processes the whole prompt and builds per-layer K/V caches, heavily influencing time to first token. Decode reuses that cache and adds one token at a time, influencing inter-token latency or tokens per second. Long prompts can make prefill expensive; long active sequences make cache reads expensive.

**Layman's answer:** Writing the full table order takes time; adding one extra chai is quick.

**Desi example:** The first railway chart requires processing the whole passenger list. Updating it with one confirmed berth is a smaller operation.

**Likely follow-up:** Does the KV cache make each decode step constant-time? No. The new query still attends over the growing history.

## Q17. What are the time and memory costs of attention?

**Technical answer:** Full attention forms conceptual pairwise scores, giving roughly `O(T²D)` arithmetic and `[B,H,T,T]` score structure. Fused kernels reduce memory traffic by avoiding full score materialization. Cached decode processes one new query against `T` cached positions, but repeated generation stays sequential. Practical bottlenecks include cache bandwidth, batching, precision, and kernel layout ([PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)).

**Layman's answer:** A full wedding seating plan compares many guests with many seats. Adding one late guest is smaller, but you still scan the available chart.

**Desi example:** Comparing every student with every project in a college placement drive grows quadratically with batch size.

**Likely follow-up:** How do GQA and sliding windows help? GQA reduces K/V heads and cache size; sliding windows limit how far each query reads, trading global context for bounded cost.

## Q18. How would you debug a from-scratch attention implementation?

**Technical answer:** Start with tiny deterministic tensors. Assert Q/K/V and score shapes, verify mask orientation, ensure unmasked rows sum to one, check future weights are zero, and compare against a trusted attention implementation. Disable dropout, use float32, inspect transposes/contiguity, and compare cached token-by-token logits with full-prefix logits. Finally overfit a tiny sequence.

**Layman's answer:** Test one pressure-cooker whistle before catering a wedding.

**Desi example:** Verify four passengers and four berths on a hand-written chart before running the reservation system for all Indian Railways.

**Likely follow-up:** What common symptom indicates a mask-direction bug? Suspiciously low training loss with poor generation, because training leaked future tokens.

## Q19. Self-attention versus cross-attention: what changes?

**Technical answer:** In self-attention, Q, K, and V are projected from the same sequence. In cross-attention, Q comes from decoder states while K and V come from encoder outputs, letting each output position retrieve information from the encoded input. Cross-attention score shape is `[B,H,T_decoder,T_encoder]`, so the two sequence axes may differ.

**Layman's answer:** Self-attention means thinking using your own notes. Cross-attention means writing while consulting a separate reference book.

**Desi example:** A translator writing English queries a fully read Hindi passage: the current English state supplies Q, while Hindi representations supply K and V.

**Likely follow-up:** Does a GPT-style decoder-only model contain encoder cross-attention? Normally no; it uses causal self-attention over one combined token stream.

## Q20. When would you choose encoder-only, decoder-only, or encoder–decoder?

**Technical answer:** Choose encoder-only when every input position may use both left and right context and the output is a label or representation. Choose decoder-only for autoregressive continuation and flexible text generation. Choose encoder–decoder when a complete source sequence conditions a separately generated target, especially structured transformations such as translation. BERT, GPT-style LMs, and T5 are canonical examples ([BERT](https://arxiv.org/abs/1810.04805), [T5](https://arxiv.org/abs/1910.10683)).

**Layman's answer:** Encoder: read the whole question. Decoder: write one word at a time. Encoder–decoder: read one document completely, then write another while referring back.

**Desi example:** Sentiment classification of a Swiggy review suits an encoder. Chat completion suits a decoder. Hindi-to-English translation naturally suits encoder–decoder.

**Likely follow-up:** Can decoder-only models perform translation? Yes, by placing source and target in one causal prompt; architecture fit is not an absolute capability boundary.

## Q21. Explain padding masks, causal masks, and loss masks.

**Technical answer:** Padding masks prevent queries from reading artificial PAD keys. Causal masks prevent position `t` from reading future keys. Loss masks or `ignore_index` prevent selected target positions—padding or sometimes prompt tokens—from contributing to the objective. They act at different stages and may be combined. Padding side must agree with position IDs and generation logic ([padding and truncation](https://huggingface.co/docs/transformers/en/pad_truncation)).

**Layman's answer:** One rule blocks empty chairs from conversation, one hides future answers, and one tells the examiner which rows not to grade.

**Desi example:** In a half-full bus row, PAD marks empty seats. A student cannot read tomorrow's answer key because of the causal mask. Blank answer-sheet rows receive no marks because of the loss mask.

**Likely follow-up:** What happens if padding is not masked? Real tokens can mix meaningless PAD content, and loss on PAD positions can dominate training.

## Q22. Estimate Transformer parameters on a whiteboard.

**Technical answer:** Ignoring biases, standard MHA is about `4D²`: Q, K, V, and output projections. A plain FFN is `2D×Dff`; SwiGLU is roughly `3D×Dff` before width adjustment. Embeddings use `V×D`, and an untied LM head adds `D×V`. Multiply per-block counts by layer count and add embeddings/norms. State assumptions because GQA, biases, tied weights, and gated FFNs change the result.

**Layman's answer:** Price the kitchen counters, storage shelves, and every repeated floor separately before quoting the building cost.

**Desi example:** For `D=768`, attention is about `2.36M` parameters and a `Dff=3072` plain FFN about `4.72M`; the FFN is the larger per-block budget.

**Likely follow-up:** Does parameter count determine runtime? No. Sequence length, memory traffic, batch, kernels, precision, and hardware utilization matter.

## Q23. Compare greedy, temperature, top-k, top-p, and beam search.

**Technical answer:** Greedy selects argmax. Temperature rescales logits before softmax; lower values sharpen and higher values flatten. Top-k keeps the best `k` tokens. Top-p keeps the smallest sorted set reaching cumulative probability `p`. Beam search keeps several high-scoring sequences and is common for constrained sequence tasks, but costs more memory/compute and can be bland for open-ended text. These methods control selection, not factual correctness ([generation strategies](https://huggingface.co/docs/transformers/en/generation_strategies)).

**Layman's answer:** Greedy orders the favourite dish. Temperature changes adventurousness. Top-k allows only `k` dishes. Top-p keeps enough popular dishes to cover most demand. Beam search carries several possible full orders before choosing.

**Desi example:** At a dhaba, low temperature repeatedly picks dal-chawal; higher temperature may try baingan bharta. Neither checks whether the ingredients are fresh.

**Likely follow-up:** What is temperature zero? Implement greedy argmax; do not literally divide logits by zero.

## Q24. What is FlashAttention, and does it make attention linear?

**Technical answer:** FlashAttention is an IO-aware exact algorithm that tiles Q/K/V blocks so the large attention matrix need not be repeatedly materialized in high-bandwidth memory. It reduces memory reads/writes and usually activation-memory pressure while preserving the dense-attention result up to numerical differences. It does not change dense attention's quadratic arithmetic in sequence length ([FlashAttention](https://arxiv.org/abs/2205.14135)).

**Layman's answer:** It cooks the same biryani recipe but organizes ingredients between cupboard and stove more efficiently; it does not remove the number of servings.

**Desi example:** A chai stall keeps the next batch's cups and masala beside the stove instead of walking to the storeroom for every cup.

**Likely follow-up:** Why can fewer FLOPs still be slower than FlashAttention? GPU runtime can be limited by memory traffic rather than arithmetic count.

## Q25. Compare MHA, MQA, and GQA.

**Technical answer:** MHA gives every query head its own K/V heads. MQA shares one K/V head across all query heads, greatly shrinking KV cache. GQA uses an intermediate number of K/V heads, with groups of query heads sharing each pair, balancing capacity and cache size ([GQA](https://arxiv.org/abs/2305.13245)). Usually `Hq` must be divisible by `Hkv`.

**Layman's answer:** MHA gives everyone a private notebook, MQA gives the whole class one notebook, and GQA gives one notebook per study group.

**Desi example:** A joint family can keep one ration ledger per person, one for the whole building, or one per floor. Per-floor ledgers are GQA.

**Likely follow-up:** Does repeating K/V in code preserve memory savings? Only if broadcasting or a native kernel avoids physically materializing all repeated heads.

## Q26. What do PagedAttention and continuous batching solve?

**Technical answer:** Variable-length requests create KV-cache allocation and fragmentation problems. PagedAttention stores cache in fixed-size non-contiguous blocks addressed through a block table, improving memory utilization. Continuous batching allows finished sequences to leave and new requests to join between decode iterations, increasing utilization under online traffic. They change serving and memory management, not learned model weights ([PagedAttention](https://arxiv.org/abs/2309.06180)).

**Layman's answer:** Store order slips in reusable cupboard compartments and seat a new table whenever another finishes instead of closing the restaurant until every table leaves.

**Desi example:** A railway platform admits the next train when one track clears; it does not wait for every train in the station to complete its full route.

**Likely follow-up:** What metric can worsen while throughput improves? Per-request latency, especially under aggressive batching or queueing.

## Q27. Compare full fine-tuning, LoRA, and QLoRA.

**Technical answer:** Full fine-tuning updates all model parameters and optimizer state. LoRA freezes the base and learns low-rank updates such as `ΔW=BA` in selected modules, greatly reducing trainable state ([LoRA](https://arxiv.org/abs/2106.09685)). QLoRA keeps a frozen quantized base and backpropagates into LoRA adapters, reducing base-weight memory further ([QLoRA](https://arxiv.org/abs/2305.14314)). Adapter rank, target modules, data, and serving support remain design choices.

**Layman's answer:** Full fine-tuning remakes the complete kurta. LoRA stitches a tailored panel onto it. QLoRA keeps the original kurta tightly folded while tailoring the panel.

**Desi example:** For a small legal-Hindi assistant, LoRA can adapt terminology without storing a separate fully updated copy of every base weight.

**Likely follow-up:** Can LoRA always match full fine-tuning? No. It constrains updates to selected low-rank subspaces; task, rank, target modules, and data decide the gap.

## Q28. What does quantization trade away?

**Technical answer:** Quantization represents weights, activations, or KV cache with fewer bits, reducing memory and sometimes increasing throughput when kernels support the format. Error can reduce quality, and dequantization or unsupported kernels can hurt latency. Weight-only, activation, and cache quantization target different bottlenecks. A valid evaluation reports precision, scheme/granularity, calibration, hardware, memory, latency, and task metrics.

**Layman's answer:** Compressing a photo saves storage, but aggressive compression may blur small text and can take work to decode.

**Desi example:** A compressed railway timetable fits on a small card, but if station abbreviations become ambiguous, memory savings have damaged the actual job.

**Likely follow-up:** Why might KV-cache quantization help only at long context? At short context, cache memory may not be the bottleneck and quantize/dequantize overhead can dominate ([cache strategies](https://huggingface.co/docs/transformers/kv_cache)).

---

## Rapid-recall table

| Cue | One-line answer | Desi hook |
|---|---|---|
| Tokenizer | Chooses discrete units and token budget | Kitchen item vocabulary |
| Embedding | ID lookup into a learned vector | Booking ID → passenger record |
| Position | Adds order/distance information | Coach and berth number |
| Q/K/V | Search, match, returned content | UPI support desk |
| Scaling | Controls dot-product variance | Normalize match scores |
| Causal mask | Blocks future keys before softmax | No future reservation rows |
| Multi-head | Multiple learned matching spaces | Cricket scouting panel |
| FFN | Nonlinear per-token computation | Family thinks after meeting |
| KV cache | Store past K/V per layer | Waiter's order slip |
| Prefill/decode | Build cache / extend it | Full order / one added chai |
| Model family | Match attention direction to task | Read, write, or read-then-write |
| Padding masks | Ignore fake rectangular-batch positions | Empty bus seats |
| FlashAttention | Same math with less memory traffic | Ingredients kept near stove |
| GQA | Share K/V within query groups | One notebook per study group |
| PagedAttention | Block-managed KV allocation | Reusable cupboard compartments |
| LoRA/QLoRA | Small trainable low-rank adapters | Tailored kurta panel |

## Whiteboard drills

1. Trace `[B,T,D]` through 8 heads and back; choose numbers and calculate `Dh`.
2. Draw a `T=4` causal mask and explain why masking happens before softmax.
3. Compute KV-cache bytes from layers, batch, context, KV heads, head width, and dtype.
4. Explain `bank` in financial and river contexts using Q/K/V.
5. Design a cached-versus-full decoding equivalence test.
6. Compare character, word, and subword tokenization for Romanized Hindi.

## Final interview rule

Do not stop at “Transformers use attention.” Explain **what problem each component solves, how the tensors move, what the cost is, and how you would test correctness**.

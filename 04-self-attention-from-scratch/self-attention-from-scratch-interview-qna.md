# Self-Attention from Scratch — Interview Q&A

[Previous: Text representations](../03-text-representations-to-attention/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Notes](self-attention-from-scratch-notes.md) · [Lab](self-attention-from-scratch-lab.ipynb) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Transformers end to end](../05-transformers-end-to-end/README.md)

These questions target recurring AI-engineering signals: can you derive the mechanism, track shapes, state API contracts, find leakage, and debug a real implementation? Answer the **Short answer** first. Expand with **Build the answer** only when invited.

The guide ends at the multi-head attention output projection. Full Transformer blocks, language-model training/generation, and KV caching belong to Week 05.

---

## 1. What problem does self-attention solve after token and positional embeddings?

**Short answer:** It lets each query position construct a context-mixed vector from allowed value positions, using learned query-key compatibility weights.

**Build the answer:** Token lookup supplies a starting representation and position information breaks order symmetry, but neither operation alone mixes information across sequence positions. Self-attention computes Q/K/V projections, scores each query against keys, normalizes allowed scores, and takes a weighted sum of values. The result is context-mixed, not guaranteed to be semantically correct; training and evaluation determine usefulness.

**Layman's answer:** Every word starts with its own card. Attention lets each card collect a learned mixture of information from other permitted cards.

**Common trap:** “Attention solves ambiguity.” It provides a mechanism that a trained model can use; it does not guarantee correct reference resolution.

---

## 2. Explain Q, K, and V without making the analogy literal.

**Short answer:** Q and K are learned projections used to compute compatibility; V is a learned projection whose rows are mixed into the output.

**Build the answer:** For one head, `Q=XW_Q`, `K=XW_K`, and `V=XW_V`. A query row interacts with every allowed key row through a dot product. The resulting normalized coefficients weight value rows. “Question, label, payload” is a useful mnemonic, but individual dimensions are not assigned human-readable meanings.

**Layman's answer:** One version of a token helps decide where to look, another helps it be found, and the third carries what gets blended.

**Desi hook:** An order slip, menu code, and prepared chai have distinct roles; the analogy breaks because attention uses learned soft matches, not an exact menu lookup.

**Likely follow-up:** Separate projections let the layer learn different feature spaces for matching and content transport.

---

## 3. Derive the single-head attention equation and shapes.

**Short answer:** `Attention(Q,K,V)=softmax((QK^T+mask)/sqrt(D_h))V`. With `Q:[B,T_q,D_h]`, `K:[B,T_k,D_h]`, and `V:[B,T_k,D_v]`, scores/weights are `[B,T_q,T_k]` and output is `[B,T_q,D_v]`.

**Build the answer:** Transposing the final two axes of K gives `[B,D_h,T_k]`, so matrix multiplication contracts `D_h` and leaves every query-key pair. Scale logits, apply a broadcast-compatible mask before softmax along `T_k`, then multiply the weights by V, contracting `T_k`.

**Layman's answer:** Make a table of how every request matches every source, normalize each request's row, then use that row as a mixing recipe.

**Implementation check:** State the softmax axis. Normalizing over query rows instead of key columns changes the operation.

---

## 4. Why is `QK^T` better called compatibility than similarity?

**Short answer:** Q and K usually come from different learned projections, so the score is directed and need not be symmetric or metric-like.

**Build the answer:** `S_ij=(X_iW_Q)·(X_jW_K)`. Because `W_Q` and `W_K` differ, `S_ij` generally differs from `S_ji`. The score need not obey a triangle inequality, be bounded, or equal cosine similarity. It is a learned bilinear compatibility used by this layer and head.

**Layman's answer:** “How well source B answers request A” need not equal “how well source A answers request B.”

**Common trap:** Calling raw attention logits probabilities or global token importance.

---

## 5. Why divide attention logits by `sqrt(D_h)`?

**Short answer:** Under a unit-variance independence approximation, a q-k dot product has variance `D_h`; division by `sqrt(D_h)` keeps variance near one and reduces premature softmax saturation.

**Build the answer:** `q·k=sum_r q_rk_r`. If components have mean zero, variance one, and approximate independence, each product contributes unit variance, so the sum's variance grows with `D_h`. Large-magnitude logits make softmax sharp and can produce very small Jacobian entries. The scaling improves conditioning; it is more precise than saying it only avoids overflow or universally prevents vanishing gradients.

**Layman's answer:** Adding many noisy votes makes totals spread out. Divide by the square root of the vote count so the scoring scale stays comparable.

**Likely follow-up:** The assumption is approximate after training, but it motivates the standard design used in the original Transformer.

---

## 6. Are attention weights probabilities?

**Short answer:** They are non-negative row-normalized mixing coefficients and can be treated mathematically like a categorical distribution, but they are not calibrated confidence or guaranteed explanations.

**Build the answer:** For a non-empty unmasked row before dropout, softmax makes allowed coefficients sum to one. They specify how value vectors are combined for one head, layer, and query. A high coefficient does not by itself establish feature importance, causality, semantic correctness, or a model-level probability.

**Layman's answer:** They are recipe proportions for this mixing step, not confidence that an ingredient explains the final dish.

**Common trap:** Reading a heatmap as a faithful explanation without interventions or other attribution evidence.

---

## 7. Why must masking happen before softmax?

**Short answer:** Setting blocked logits to `-inf` before softmax gives blocked positions zero weight while renormalizing the allowed positions to sum to one.

**Build the answer:** If you softmax first and then zero blocked weights, the remaining row usually sums below one unless renormalized. If you multiply blocked logits by zero before softmax, those entries become finite zero logits and can receive positive mass. Add a blocking bias—conceptually `-inf`—before normalization.

**Layman's answer:** Remove ineligible candidates before dividing the prize; crossing them out after the division leaves part of the prize unassigned.

**Desi hook:** Do not allocate train seats and then delete ineligible bookings. Exclude them before normalizing the allocation.

**Implementation check:** Assert every blocked weight is zero and every non-empty allowed row sums to one.

---

## 8. What is the difference between padding and causal masks?

**Short answer:** A padding mask blocks non-content key positions created for batching; a causal mask blocks future key positions to prevent information leakage.

**Build the answer:** A key-validity mask starts as `[B,T_k]` and broadcasts over heads and queries. A causal mask is usually `[T_q,T_k]` and, for square left-to-right self-attention, permits `j<=i`. Their conjunction produces a combined allow mask. They solve different problems and can appear together.

**Layman's answer:** Padding marks empty seats. Causality says today cannot read tomorrow's newspaper.

**Likely follow-up:** Padding commonly varies by batch item; the same triangular causal pattern can be shared across the batch.

---

## 9. How should a padding mask broadcast to attention scores?

**Short answer:** A valid-key mask `[B,T_k]` becomes `[B,1,1,T_k]` so it broadcasts across `H` and `T_q` to scores `[B,H,T_q,T_k]`.

**Build the answer:** The last axis of scores indexes keys/values, so validity must align with that axis. Unsqueezing as `[B,1,T_k,1]` is a serious bug: it may broadcast against queries or fail depending on dimensions. Write axis names beside every reshape.

**Layman's answer:** The “empty” label belongs to source columns, so repeat it down every request row and across every head.

**Implementation check:** Use two sequences with different padding lengths; a single-example test can hide a batch-axis error.

---

## 10. What happens when a query row is fully masked?

**Short answer:** Softmax over all `-inf` is undefined and may return NaNs; the implementation needs an explicit policy such as preventing the row or returning zero weights/output.

**Build the answer:** Stable softmax subtracts a row maximum, but the maximum of all `-inf` is still `-inf`, leading to invalid subtraction and a zero denominator. Kernel behavior can differ, so test the exact API, version, dtype, and device. A reference implementation can detect `allow.any(-1)==False`, temporarily use safe logits, and replace the resulting row with zeros.

**Layman's answer:** You cannot divide a budget among zero eligible recipients unless you define what “nobody receives anything” means.

**Common trap:** Replacing `-inf` with `-1e9` and assuming it is equally safe in every low-precision dtype.

---

## 11. Does a key-padding mask automatically zero padded query outputs?

**Short answer:** No. It prevents padded keys/values from being used, but a padded query row may still attend to valid keys and produce a nonzero output.

**Build the answer:** Key masking controls source columns. Query validity is a separate contract. You may zero padded output rows with `output *= valid[:,:,None]`, include query validity in an allow mask if the API handles fully masked rows safely, or ignore padded rows in all downstream losses. State which policy the system uses.

**Layman's answer:** Blocking an empty seat from speaking does not stop a request originating from that seat unless you block that request separately.

**Implementation check:** Assert both blocked key weights and the chosen padded-query policy.

---

## 12. What exactly is the weighted-value step?

**Short answer:** `C=PV`, where `P:[B,H,T_q,T_k]` and `V:[B,H,T_k,D_v]`, producing `C:[B,H,T_q,D_v]`.

**Build the answer:** For each query, head, and feature, the operation sums over key positions: `C[b,h,i,:]=sum_j P[b,h,i,j]V[b,h,j,:]`. Before attention dropout, a valid softmax row gives a convex combination of allowed value rows. Keys determine weights; values contribute content.

**Layman's answer:** The score table becomes a recipe, and the value rows are the ingredients being mixed.

**Desi hook:** In a thali mixture, proportions multiply the dishes, not the menu codes used to choose them.

**Common trap:** Multiplying weights by K instead of V.

---

## 13. How does multi-head attention reshape tensors?

**Short answer:** Project `[B,T,D]`, view as `[B,T,H,D_h]`, transpose to `[B,H,T,D_h]`, run attention, transpose back, merge to `[B,T,D]`, then apply `W_O`.

**Build the answer:** With `D=H*D_h`, each fused Q/K/V tensor can be partitioned across heads without changing the number of elements. The transpose places sequence and head axes where batched matrix multiplication expects them. After attention, reverse that layout. A transposed tensor may be non-contiguous, so use `contiguous().view(...)` or a safe `reshape`.

**Layman's answer:** Split one wide workbench into parallel lanes, let every lane mix independently, join the lanes, then use one learned mixer to recombine them.

**Implementation check:** Verify `merge(split(x))==x` before debugging attention math.

---

## 14. Why is the output projection `W_O` needed?

**Short answer:** It learns how to recombine concatenated head features and returns the model-width output contract.

**Build the answer:** Concatenation only places head outputs side by side. `W_O:[D,D]` permits learned linear interaction across those subspaces and produces `Y:[B,T,D]`. In the standard equal-width design, Q/K/V and output projections together have roughly `4D^2` weights, ignoring biases.

**Layman's answer:** Putting several camera feeds on one screen is concatenation; the director's learned edit is `W_O`.

**Common trap:** Averaging heads and claiming it is equivalent to concatenation plus a learned projection.

---

## 15. Does each attention head learn one unique linguistic relationship?

**Short answer:** No. Heads provide separate learned subspaces, but specialization is emergent, not assigned or guaranteed, and many heads can be redundant.

**Build the answer:** Analyses of trained Transformers find some heads correlated with positional, syntactic, or coreference patterns, while pruning studies also find substantial redundancy. One head can encode mixed behavior; multiple heads can learn similar behavior. “Head 3 does syntax” is a hypothesis requiring model-specific evidence.

**Layman's answer:** A project team has separate members, but job titles do not guarantee unique work; some specialize, some overlap.

**Likely follow-up:** More heads at fixed `D` reduce `D_h`; choose head count by architecture constraints and controlled evaluation.

---

## 16. What is the compute and memory complexity of full self-attention?

**Short answer:** Attention pairwise compute is `O(BHT^2D_h)=O(BT^2D)` when `HD_h=D`; explicit score/weight storage is `O(BHT^2)`, plus dense projection cost `O(BTD^2)`.

**Build the answer:** `QK^T` and `PV` each touch all query-key pairs and head features. The score tensor has `B*H*T*T` elements. Optimized exact-attention kernels may avoid writing the full matrix to high-bandwidth memory, improving memory traffic, but they do not turn the exact pairwise arithmetic into linear-in-`T` work.

**Layman's answer:** Doubling sequence length roughly quadruples the pair table.

**Desi hook:** If every wedding guest may interact with every other guest, possible pairs grow roughly with guests squared—even if the event manager processes tables in blocks.

**Common trap:** Saying the entire Transformer block is only `O(T^2)` and ignoring projection/FFN terms, width, batch, heads, dtype, and kernels.

---

## 17. How do self-attention and cross-attention differ?

**Short answer:** Self-attention obtains Q/K/V from the same sequence; cross-attention obtains queries from one sequence and keys/values from another.

**Build the answer:** In self-attention, `T_q=T_k` commonly holds. Cross-attention can produce rectangular scores `[B,H,T_q,T_k]`. The scaled dot-product operation is the same; source tensors and masks differ. Full encoder-decoder placement is a Week 05 topic.

**Layman's answer:** Self-attention consults the same document; cross-attention asks one document to consult another memory.

**Implementation check:** Never assume square masks when `T_q` and `T_k` can differ.

---

## 18. What are PyTorch's Boolean mask conventions for SDPA and `MultiheadAttention`?

**Short answer:** In functional SDPA, Boolean `True` means **allowed**. In `nn.MultiheadAttention` Boolean `key_padding_mask` and `attn_mask`, `True` means **blocked**.

**Build the answer:** `F.scaled_dot_product_attention` accepts an `attn_mask` broadcastable to `[B,...,H,T_q,T_k]`; its Boolean false entries receive negative-infinity bias. `nn.MultiheadAttention` instead treats true Boolean entries as positions not allowed to attend. Its key-padding mask is `[B,T_k]`, while its attention mask is `[T_q,T_k]` or `[B*H,T_q,T_k]`.

**Layman's answer:** One API's tick means “enter”; the other's tick means “do not enter.” Read the gate sign every time.

**Desi hook:** It is like two railway apps where a green toggle means “include” in one and “exclude” in another—blindly reusing the flag reverses the journey.

**Implementation check:** Name masks `allow_mask` or `block_mask`, not merely `mask`, and test one known blocked cell.

---

## 19. What dropout trap exists in functional scaled-dot-product attention?

**Short answer:** Functional SDPA applies dropout whenever `dropout_p>0`, even if a surrounding module is in evaluation mode; pass `0.0` explicitly during evaluation.

**Build the answer:** A module wrapper should call `F.scaled_dot_product_attention(..., dropout_p=self.p if self.training else 0.0)`. For parity tests, set dropout to zero in both implementations and use evaluation mode for modules. Attention dropout is applied to normalized weights and can make an individual training-time row no longer sum to one after rescaling.

**Layman's answer:** The function follows the number you pass, not the mood of the outer module.

**Common trap:** Calling `model.eval()` and assuming every functional call automatically disables stochastic behavior.

---

## 20. How would you prove your from-scratch implementation matches PyTorch?

**Short answer:** Use identical inputs and weights, align storage transposes and mask conventions, disable dropout, run in the same dtype/device, and compare outputs plus per-head weights within a justified tolerance.

**Build the answer:** Load `W_Q.T`, `W_K.T`, and `W_V.T` into `nn.MultiheadAttention.in_proj_weight`, and `W_O.T` into `out_proj.weight`. Use `batch_first=True`, `average_attn_weights=False`, and consistent Boolean block masks. First compare Q/K/V, scores, weights, head contexts, and merged output in small steps; a final output-only comparison can hide compensating bugs.

**Layman's answer:** Give two cooks the same ingredients, measurements, and recipe settings, then compare each intermediate bowl—not just the plated dish.

**Implementation check:** Print maximum absolute differences and fail loudly if they exceed tolerance.

---

## 21. An attention implementation produces NaNs or future-token leakage. How do you debug it?

**Short answer:** Inspect mask meaning/shape, all-masked rows, softmax stability, dtype, and the exact query-key cell that should be blocked before inspecting the rest of the model.

**Build the answer:** For leakage, construct a tiny causal example and assert every `j>i` weight is zero. For NaNs, check finiteness after projections, raw/scaled scores, mask addition, softmax, and value mixing; specifically count rows with zero allowed keys. Verify softmax is on the key axis, scale uses `D_h`, masks share dtype/device, and no post-softmax mask or zero-logit mask is used.

**Layman's answer:** Trace the water line valve by valve until the first leak appears.

**Desi hook:** Debug one UPI transaction ID through each service instead of staring at the final dashboard total.

**Likely follow-up:** Add these invariants as automated unit tests so the bug cannot silently return.

---

## 22. What is still missing after multi-head attention returns `[B,T,D]`?

**Short answer:** A complete Transformer block still needs residual/norm/FFN design, and an end-to-end language model still needs an output head, objective, training loop, and generation logic.

**Build the answer:** Week 04 has implemented the attention sublayer only. Shape preservation makes it possible to add a residual path, but it does not mean that path has already been applied. LayerNorm/RMSNorm placement, feed-forward transformations, full encoder/decoder architecture, causal language-model training, decoding, and KV caching are separate mechanisms with their own contracts.

**Layman's answer:** We built the communication desk, not the entire office, training program, or delivery system.

**Common trap:** Calling a standalone MHA module “the Transformer.”

---

## Rapid-fire implementation checks

1. What axis does softmax use? **The key/source axis `T_k`, the last score axis.**
2. What is the score shape? **`[B,H,T_q,T_k]`.**
3. What dimension sets the scale? **Per-head key width `D_h`.**
4. Why transpose K? **To contract its feature axis with Q while retaining every query-key pair.**
5. What must divide evenly in the common design? **`D % H == 0`.**
6. Does more heads change the standard fused-projection parameter count at fixed `D`? **No; it remains about `4D^2` without biases.**
7. Can a masked key receive nonzero weight? **Not in a correctly implemented pre-softmax hard mask.**
8. Can a padded query output be nonzero? **Yes, unless query rows are separately handled.**
9. What does SDPA Boolean `True` mean? **Allow.**
10. What does MHA Boolean `True` mean? **Block.**
11. Why disable dropout for parity? **Otherwise stochastic masks make results differ and change weight sums.**
12. Is attention symmetric? **Generally no, because Q/K projections differ and masks can be directed.**
13. Is an attention heatmap an explanation? **It is a diagnostic view, not standalone causal proof.**
14. What is Week 04's last learned operation? **The multi-head output projection `W_O`.**

---

## Interview-source note

Question selection emphasizes “why, when, failure, and implementation” rather than rote definitions, following the methodology in [Machine Learning Interviews](https://huyenchip.com/ml-interviews-book/contents/0-about-the-questions.html) and cross-checking [Deep Learning Interviews](https://arxiv.org/abs/2201.00650). Technical answers are grounded in the [original Transformer paper](https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html), official [PyTorch SDPA](https://docs.pytorch.org/docs/2.6/generated/torch.nn.functional.scaled_dot_product_attention.html) and [PyTorch 2.6 `MultiheadAttention`](https://docs.pytorch.org/docs/2.6/generated/torch.nn.MultiheadAttention.html) documentation, and primary head-analysis/interpretability studies linked from the notes.

[Previous: Text representations](../03-text-representations-to-attention/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Notes](self-attention-from-scratch-notes.md) · [Lab](self-attention-from-scratch-lab.ipynb) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Transformers end to end](../05-transformers-end-to-end/README.md)

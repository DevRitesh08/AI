# Training a Small Modern LLM — AI Engineering Interview Guide

Use this guide for spoken practice. Start with the “say this” answer, then use the intuition, example, and follow-up to deepen it.

The question set triangulates recurring model-training and debugging themes from the [Machine Learning Interviews Book](https://huyenchip.com/ml-interviews-book/), [Deep Learning Interviews](https://arxiv.org/abs/2201.00650), and current AI-engineering interview guides. Implementation answers are grounded in primary papers, PyTorch documentation, and a compact reference implementation such as [nanoGPT](https://github.com/karpathy/nanoGPT).

Companion material: [module guide](README.md) · [notes](small-modern-llm-training-notes.md) · [notebook](small-modern-llm-training-lab.ipynb)

## Answer framework: **Objective → Shapes → Signal → Failure check**

1. State the learning objective.
2. Give the important input/output shapes.
3. Explain where the training signal comes from.
4. Name a diagnostic that could falsify your answer.

---

## Q1. What objective does a causal language model optimize?

**Technical answer — say this:** It maximizes the likelihood of each next token conditioned on previous tokens, or equivalently minimizes negative log-likelihood: `L = -Σ_t log p(x_t | x_<t)`. Teacher forcing supplies the true prefix during training, and a causal mask prevents access to future tokens. Cross-entropy is the per-position classification loss over the vocabulary.

**High-recall intuition:** Read the past, bet on the next token, receive the answer, update the betting strategy.

**Desi example:** Given “chai ke saath ___,” the model predicts a distribution over “biscuit,” “samosa,” and every other token. The real next token supplies the correction.

**Likely follow-up:** Is generation trained directly? Usually no. Standard pretraining optimizes next-token likelihood; generation quality emerges from repeating that conditional prediction.

## Q2. Why are targets shifted by one token?

**Technical answer — say this:** For a token sequence `z[0:L+1]`, inputs are `x=z[0:L]` and targets are `y=z[1:L+1]`. Logits at input position `t` are compared with the token at `t+1`. The shift creates `L` supervised next-token examples from one window. Without it, the model may be trained to copy the current token instead of predict the next one.

**High-recall intuition:** Every word asks, “Who comes immediately after me?”

**Desi example:** In antakshari practice, each sung line is the clue and the next line is the target. Grading a line against itself would teach copying, not continuation.

**Likely follow-up:** What are the shapes? Commonly `x,y:[B,T]`, logits `[B,T,V]`, and flattened loss inputs `[B·T,V]` against `[B·T]`.

## Q3. Character tokenizer versus subword tokenizer: how would you choose?

**Technical answer — say this:** Character tokenization has a tiny vocabulary and no unknown-word problem, but creates long sequences and makes each prediction less semantically meaningful. Subword methods use a larger vocabulary to shorten sequences and reuse pieces across words, usually improving practical efficiency. The choice affects vocabulary projection cost, context coverage, multilingual behavior, and deployment compatibility; tokenizer and model checkpoints must stay aligned.

**High-recall intuition:** Characters are loose grains of rice; subwords are ready spoonfuls.

**Desi example:** Writing “Bengaluru” letter by letter needs nine steps. A subword tokenizer might use “Bengal” + “uru,” saving steps while still handling a new name by smaller pieces.

**Likely follow-up:** Why use character models for learning? They make the complete data pipeline transparent and eliminate tokenizer complexity, though they are not representative of production token efficiency.

## Q4. How should text data be split, and what is leakage?

**Technical answer — say this:** Validation data must be excluded from optimization and should represent future or unseen use. For ordered or duplicated corpora, a naive random row split can put near-identical passages or later information in both sets, inflating validation performance. Split at a meaningful document, user, source, or time boundary; deduplicate across splits; fit tokenizer statistics only according to the evaluation protocol.

**High-recall intuition:** A mock exam is useless if its answer sheet leaked into tuition homework.

**Desi example:** If the same coaching-centre PDF appears in train and validation with a different filename, the student looks brilliant by memory, not understanding.

**Likely follow-up:** Is a chronological split always best? Only when deployment predicts the future; the split should mimic the actual generalization boundary.

## Q5. How does a random batch sampler create training examples?

**Technical answer — say this:** Store token IDs in a one-dimensional stream. Sample start indices `i`, take `x = data[i:i+T]` and `y = data[i+1:i+T+1]`, and stack `B` windows. Valid starts end at least `T+1` tokens before the stream boundary. Random windows reduce correlation between successive optimizer updates; pinning memory and asynchronous device copies can improve throughput.

**High-recall intuition:** Cut many overlapping “question → next-answer” strips from one long newspaper.

**Desi example:** From a continuous cricket commentary scroll, randomly pick 128-word clips. Each word predicts the next; the final word needs one extra target just outside the input clip.

**Likely follow-up:** Why not sample validation randomly on every report? A fixed evaluation set gives lower-noise comparisons; random validation batches estimate the same split but can obscure small regressions.

## Q6. What exact shape and dtype contract does cross-entropy expect?

**Technical answer — say this:** For token classification, logits contain unnormalized scores shaped `[N,C]` or `[N,C,*]`, while targets contain integer class indices of dtype `long`, shaped `[N]` or `[N,*]`. For language modeling, reshape `[B,T,V]` logits to `[B·T,V]` and `[B,T]` targets to `[B·T]`. Do not apply softmax first: the loss combines log-softmax and negative log-likelihood stably ([PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)).

**High-recall intuition:** Give the examiner raw marks for every option and one integer answer key—not already-rounded percentages.

**Desi example:** For each KBC question, the model submits four raw option scores; the answer key is simply option index `2`, not a four-number one-hot sheet.

**Likely follow-up:** How do padding tokens work? Pass their ID as `ignore_index` or mask those loss positions so they contribute no gradient.

## Q7. What loss should an untrained model have?

**Technical answer — say this:** If predictions are roughly uniform over vocabulary size `V`, expected cross-entropy is `ln(V)` nats and perplexity is `V`. It is a useful smoke test, not a strict theorem: biased initialization and nonuniform token frequencies can shift it. Perplexity is `exp(mean NLL)` only when the loss uses natural logarithms and comparable tokenization.

**High-recall intuition:** With `V` equally likely doors, surprise is `ln(V)` and average guesses needed feels like `V`.

**Desi example:** With 10 equally likely mithai boxes and no clue, chance is `1/10`; the surprise of the true box is `ln(10) ≈ 2.30`.

**Likely follow-up:** Can perplexity compare models using different tokenizers? Not cleanly, because each model defines different prediction units and sequence lengths.

## Q8. Walk through one correct training iteration.

**Technical answer — say this:** Set training mode, fetch `x,y`, run the forward pass under the chosen precision context, compute mean loss, clear or deliberately accumulate gradients, backpropagate, optionally unscale and clip, call the optimizer step, and update the mixed-precision scaler if used. Periodically evaluate without gradient tracking, log learning rate and tokens processed, and checkpoint enough state to resume. A compact working reference is [nanoGPT's training loop](https://github.com/karpathy/nanoGPT/blob/master/train.py).

**High-recall intuition:** **Batch → predict → compare → blame backward → update → check.**

**Desi example:** A coaching class gives a test, grades it, traces each mistake to weak topics, changes the study plan, then schedules a fresh mock—without editing the answer key.

**Likely follow-up:** Why clear gradients? PyTorch accumulates into `.grad`; forgetting changes the effective update and can eventually exhaust memory.

## Q9. What is gradient accumulation, and how does it affect the effective batch size?

**Technical answer — say this:** Gradient accumulation runs several microbatches before one optimizer step. With data parallelism, effective examples per update are approximately `micro_batch × accumulation_steps × world_size`; for language models multiply by sequence length to get tokens per update. Divide each microbatch loss by the number of accumulation steps, or equivalently normalize accumulated gradients, to match the mean-loss scale of one large batch.

**High-recall intuition:** Fill one water tank with several small buckets before opening the irrigation valve.

**Desi example:** A kirana shop cannot carry a month's stock in one tempo, so four small deliveries are added to the same inventory before one monthly payment is made.

**Likely follow-up:** Is it exactly equivalent to a large batch? Not always—dropout masks differ, BatchNorm would differ, numerical order differs, and optimizer stepping/schedules happen less frequently.

## Q10. Why is AdamW commonly used for Transformer training?

**Technical answer — say this:** Adam adapts each parameter's step using moving averages of gradients and squared gradients, which handles noisy and differently scaled directions well. AdamW decouples weight decay from the gradient-based adaptive update, making regularization semantics cleaner than adding L2 directly inside Adam's gradient ([PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)). Biases and normalization scale parameters are often excluded from decay, but the choice should be explicit and tested.

**High-recall intuition:** AdamW uses a separate steering wheel for learning and brake pedal for weight shrinkage.

**Desi example:** A delivery rider adjusts speed differently for potholes and open road, while a separate traffic rule limits long-term speeding. Mixing both rules into one signal makes the effect harder to control.

**Likely follow-up:** Why not always use SGD? SGD is simple and can generalize well, but often needs more careful scaling and momentum tuning for Transformer pretraining.

## Q11. Why use learning-rate warmup and decay?

**Technical answer — say this:** Early optimizer moments and network activations are poorly calibrated, so immediately applying the peak learning rate can destabilize training. Warmup increases the rate gradually; a later cosine or linear decay reduces update noise as the model approaches a basin. The schedule should be defined by optimizer steps or tokens, especially when accumulation or distributed world size changes.

**High-recall intuition:** Warm the tawa before full-speed dosa production; lower the flame near the finish.

**Desi example:** A new driver first learns in an empty colony lane, then reaches highway speed, and slows when entering a tight parking spot.

**Likely follow-up:** What breaks when batch configuration changes? If the schedule is step-based, tokens seen at each learning rate change unless you recompute step counts.

## Q12. What does gradient clipping solve, and what does it not solve?

**Technical answer — say this:** Global norm clipping rescales all gradients when their combined norm exceeds a threshold, limiting a single extreme update. With automatic mixed precision, unscale gradients before clipping. It can prevent transient explosions but does not repair a systematically excessive learning rate, bad data, unstable operations, or NaNs already created in the forward pass.

**High-recall intuition:** It is a circuit breaker, not an electrician.

**Desi example:** A pressure cooker's safety valve handles a sudden spike; it cannot fix a permanently blocked vent or the wrong stove setting.

**Likely follow-up:** What would you log? Pre-clip and post-clip gradient norms, clipping frequency, loss scale, learning rate, and the first non-finite layer.

## Q13. What is the difference among `train()`, `eval()`, `no_grad()`, and inference mode?

**Technical answer — say this:** `model.train()` and `model.eval()` change module behavior such as dropout and BatchNorm; they do not enable or disable gradient tracking. `torch.no_grad()` disables recording for operations in its context, reducing evaluation memory. `torch.inference_mode()` is even more restrictive and can reduce overhead further when tensors will not re-enter autograd. Evaluation usually needs both `model.eval()` and a no-grad context ([PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html)).

**High-recall intuition:** `eval()` changes classroom rules; `no_grad()` tells the accountant to stop saving receipts.

**Desi example:** During a mock-exam report, dropout must stop randomly hiding questions, and the school need not retain every rough-work step for backward grading.

**Likely follow-up:** Why restore training mode? Leaving the model in evaluation mode disables dropout and silently changes subsequent training behavior ([PyTorch Dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html)).

## Q14. How would you debug a model that does not learn?

**Technical answer — say this:** First try to overfit one tiny batch. Verify shifted targets, vocabulary ranges, masking, logits/loss shapes, nonzero gradients, changing parameters, and a plausible initial loss near `ln(V)`. Remove dropout and augmentation, use full precision, simplify the model, and inspect one prediction manually. If it cannot memorize a tiny batch, the issue is usually pipeline, graph, optimization, or capacity—not generalization.

**High-recall intuition:** Before opening a restaurant chain, prove the kitchen can cook one plate correctly.

**Desi example:** If a student cannot memorize five flashcards after repeated practice, buying ten lakh more flashcards will not solve the teaching bug.

**Likely follow-up:** What if tiny-batch loss decreases but normal training does not? Inspect sampling, learning-rate schedule, regularization, data quality, batch scale, and validation distribution.

## Q15. How would you debug NaNs or an exploding loss?

**Technical answer — say this:** Reproduce with a fixed seed and one batch, then find the first non-finite activation, loss, gradient, or parameter. Temporarily use float32, lower the learning rate, verify stable cross-entropy usage, inspect input/token ranges and masks, unscale before clipping, and enable anomaly detection only for a small reproduction because it is slow. Log gradient norms and AMP scale changes; never simply skip every bad batch without finding the source.

**High-recall intuition:** Find the first burnt wire, not the last room that lost power.

**Desi example:** If a wedding kitchen runs out of food, trace guest count, portion calculation, and serving counter in order. The empty final vessel only shows where the failure surfaced.

**Likely follow-up:** Why can softmax cause problems? Large logits can overflow in naive implementations; use fused stable cross-entropy/attention kernels and avoid manually exponentiating logits.

## Q16. Interpret common training-loss and validation-loss patterns.

**Technical answer — say this:** If both are high and falling slowly, suspect underfitting, too little capacity, or weak optimization. If training falls while validation rises, suspect overfitting or distribution mismatch. If both plateau immediately, verify data, targets, gradients, learning rate, and capacity. If validation is lower than training, dropout/augmentation during training or easier validation data may explain it. Compare smoothed trends under identical evaluation settings rather than one noisy point.

**High-recall intuition:** Training marks show homework mastery; validation marks show an unseen mock exam.

**Desi example:** A coaching student scoring 98 on repeated class sheets but 55 on a new JEE mock has memorized the sheet pattern or studied the wrong distribution.

**Likely follow-up:** What is early stopping? Preserve the checkpoint with the best relevant validation metric and stop after a justified patience window, instead of trusting the final step.

## Q17. Explain temperature, top-k, and top-p sampling.

**Technical answer — say this:** Temperature divides logits before softmax: values below 1 sharpen the distribution and values above 1 flatten it. Top-k keeps only the `k` highest-probability tokens. Top-p keeps the smallest sorted set whose cumulative probability reaches `p`. These controls affect diversity, not factuality guarantees. Apply truncation consistently, renormalize, and include a deterministic greedy mode for testing.

**High-recall intuition:** Temperature changes adventurousness; top-k limits the menu count; top-p keeps enough dishes to cover most appetite probability.

**Desi example:** At a dhaba, low temperature means ordering the usual dal-chawal. High temperature encourages experiments. Top-k says “choose among five dishes”; top-p says “keep dishes covering 90% of what customers usually order.”

**Likely follow-up:** Can temperature zero be used literally? Implement it as greedy argmax rather than division by zero.

## Q18. How does a KV cache change text generation?

**Technical answer — say this:** Without caching, every decode step recomputes keys and values for the entire prefix. A KV cache stores past K/V per layer and appends only the new token's K/V. This greatly reduces repeated compute but consumes memory proportional to layers, batch, context length, KV heads, head dimension, and bytes per element. Position offsets and causal masking must remain correct; GQA reduces the cache through fewer KV heads.

**High-recall intuition:** The waiter remembers the existing order and only writes the new item.

**Desi example:** When one more cousin joins a restaurant table, the waiter should add one dosa—not ask all 20 relatives to repeat their complete order.

**Likely follow-up:** How would you test it? Compare logits from full-prefix and cached token-by-token decoding in evaluation mode within a numerical tolerance.

## Q19. How should model size, data, and compute be balanced?

**Technical answer — say this:** For a fixed compute budget, spending everything on parameters can leave a model undertrained; spending everything on tokens can leave insufficient capacity. Compute-optimal scaling studies jointly vary model size and training tokens rather than treating either alone as the target. Chinchilla found that then-common large models were often undertrained and argued for scaling data with parameters under its experimental regime ([Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)). Exact ratios are not timeless constants: data quality, architecture, reuse, inference budget, and downstream goals matter.

**High-recall intuition:** Exam performance depends on student capacity, good books, and study hours—not any one in isolation.

**Desi example:** Hiring a brilliant UPSC candidate and giving one page to study wastes capacity; giving a library to a child with one evening also fails. Balance learner, material, and time.

**Likely follow-up:** Why might deployment choose a compute-suboptimal training point? A smaller model trained on more tokens can cost more to train but be cheaper to serve repeatedly.

## Q20. What must a reliable checkpoint contain?

**Technical answer — say this:** Save model weights, optimizer state, scheduler state, step/token count, AMP scaler state, configuration, tokenizer/version, and enough RNG/sampler state for the desired reproducibility. Write atomically, keep a known-good checkpoint, and test restoration by resuming for several steps. Record code and data versions because identical weights without their preprocessing contract are not a reproducible model.

**High-recall intuition:** A checkpoint is a complete railway journey ticket, not merely the passenger's photo.

**Desi example:** To restart a paused biryani recipe, you need the pot's contents, current flame, elapsed dum time, ingredient list, and next step—not just a photo of the handi.

**Likely follow-up:** Is exact bitwise resumption always possible? Not across every device/kernel configuration; define the reproducibility level and test numerical or metric equivalence.

---

## 2-minute rapid recall

| Interview cue | Recall line | Practical check |
|---|---|---|
| Objective | Predict next token from past tokens | Shift targets by one |
| Shapes | `[B,T] → [B,T,V]` | Flatten to `[B·T,V]` for CE |
| Baseline | Uniform loss `≈ ln(V)` | Perplexity `≈ V` |
| Loop | Batch → forward → loss → backward → step | Clear/normalize gradients |
| Accumulation | Several microbatches, one update | Track tokens per optimizer step |
| AdamW | Adaptive update + decoupled decay | Correct no-decay groups |
| Stability | Warmup, finite checks, clipping | Overfit one batch first |
| Evaluation | `eval()` plus no-grad | Restore `train()` afterward |
| Sampling | Temperature + truncation | Keep greedy test mode |
| Generation | Cache past K/V | Compare cached/full logits |

## Coding and whiteboard drills

1. Write `get_batch` from a 1-D token stream and prove its last valid start index.
2. Given `[B,T,V]`, write the cross-entropy call and explain every reshape.
3. Calculate effective tokens per optimizer step for a distributed accumulated batch.
4. Write a 20-line loop that can intentionally overfit one batch.
5. Diagnose three curves: underfit, overfit, and validation lower than training.
6. Derive KV-cache memory from layers, context, KV heads, head width, batch, and dtype.
7. Compare greedy, temperature, top-k, and top-p on the same logits.

## Final interview rule

When asked about training, do not recite a framework loop. Connect **the probability objective, tensor shapes, optimization signal, system cost, and a test that proves the implementation is correct**.

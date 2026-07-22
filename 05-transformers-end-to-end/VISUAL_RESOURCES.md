# Week 05 Visual Resources

[Previous: Self-attention](../04-self-attention-from-scratch/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Notes](transformers-end-to-end-notes.md) · [Interview guide](transformers-end-to-end-interview-qna.md) · [Next: Modern upgrades](../06-modern-transformer-upgrades/README.md)

Week 05 uses eight original semantic SVGs. They were built locally because the lesson needs exact tensor responsibilities, a corrected layer-wise cache explanation, and a strict Week 06/07 boundary; popular online diagrams rarely show all three cleanly and often lack a reusable-image license.

| Visual | Concept explained | Local file | Intended placement | Status | Selection reason |
|---|---|---|---|---|---|
| Week 05 boundary | Week 04 input, Week 05 ownership, separate Week 06/07 handoffs | [`assets/week05-boundary.svg`](assets/week05-boundary.svg) | Notes opening and final boundary | Original | Prevents modern upgrades and training-loop work from leaking into this systems-integration week. |
| End-to-end LM flow | Text and IDs through blocks, final norm, LM head, logits, selection, and append loop | [`assets/end-to-end-lm-flow.svg`](assets/end-to-end-lm-flow.svg) | Notes §1 | Original | Makes the neural network call distinct from the outer autoregressive loop. |
| Vanilla decoder block | Residual stream, LayerNorm, masked MHA, FFN, dropout, and pre/post-norm equations | [`assets/vanilla-decoder-block.svg`](assets/vanilla-decoder-block.svg) | Notes §2 | Original | Shows both ordering variants without falsely presenting pre-norm as the 2017 layout. |
| Architecture families | Encoder-only, decoder-only, encoder–decoder, self-attention, and cross-attention | [`assets/architecture-families.svg`](assets/architecture-families.svg) | Notes §4 | Original | Turns family selection into an information-flow decision. |
| Mask taxonomy | Causal read mask, key-padding read mask, and loss-grading mask | [`assets/mask-taxonomy.svg`](assets/mask-taxonomy.svg) | Notes §5 | Original | Separates tensors that are often collapsed into the phrase “attention mask.” |
| Training versus decoding | Teacher-forced parallel forward computation versus sequential token creation | [`assets/training-vs-decoding.svg`](assets/training-vs-decoding.svg) | Notes §6 | Original | Corrects the common claim that causal training itself must run token by token. |
| Layer-wise KV cache | Current Q/K/V, same-layer cached K/V, append logic, and invalidation boundary | [`assets/kv-cache-layer-flow.svg`](assets/kv-cache-layer-flow.svg) | Notes §7 | Original | Replaces the donor's incorrect “same token ID means same K/V” explanation. |
| Memory and latency accounting | Weights, activations, training state, attention work, cache, TTFT, and TPOT | [`assets/memory-latency-accounting.svg`](assets/memory-latency-accounting.svg) | Notes §9 | Original | Keeps parameter, memory, and serving questions from being answered with one misleading number. |

## Research-linked visual companions

- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) is a widely used visual introduction to encoder–decoder flow.
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/) connects the original architecture to an executable implementation.
- [3Blue1Brown — Attention in transformers](https://www.3blue1brown.com/lessons/attention/) gives animated attention intuition; Week 04 owns the exact derivation.
- [Hugging Face caching explanation](https://huggingface.co/docs/transformers/main/cache_explanation) shows the current library cache contract and update loop.

No image is copied from these pages. Local claims are grounded in the [original Transformer paper](https://arxiv.org/abs/1706.03762), the [pre-LN analysis by Xiong et al.](https://proceedings.mlr.press/v119/xiong20b.html), and official [PyTorch Transformer](https://docs.pytorch.org/docs/stable/generated/torch.nn.Transformer.html) and [Hugging Face cache](https://huggingface.co/docs/transformers/kv_cache) documentation.

## Visual QA contract

- Every SVG is `1200×700`, uses `viewBox="0 0 1200 700"`, and includes `<title>`, `<desc>`, `role="img"`, and `aria-labelledby`.
- Meanings are repeated in prose and labels; no conclusion depends on color alone.
- XML parsing, native-size raster rendering, and visual inspection must pass before completion.
- The notes use local relative paths only, so the core lesson remains readable offline.

[Previous: Self-attention](../04-self-attention-from-scratch/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Notes](transformers-end-to-end-notes.md) · [Interview guide](transformers-end-to-end-interview-qna.md) · [Next: Modern upgrades](../06-modern-transformer-upgrades/README.md)

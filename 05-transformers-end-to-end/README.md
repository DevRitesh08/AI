# Week 05 — Transformers End to End

Previous: [Self-attention](../04-self-attention-from-scratch/README.md) · [Curriculum home](../README.md) · Next: [Modern upgrades](../06-modern-transformer-upgrades/README.md)

## Learning objectives

- Follow the complete path from raw text to logits and next-token generation.
- Distinguish encoder-only, decoder-only, and encoder–decoder architectures.
- Track attention, residual, normalization, feed-forward, masking, and output-head shapes.
- Explain training versus cached autoregressive decoding.
- Reason about generation controls, memory, latency, and common implementation failures.

## Recommended order

1. [Transformers end-to-end notes](transformers-end-to-end-notes.md)
2. Revisit the [self-attention lab](../04-self-attention-from-scratch/self-attention-from-scratch-lab.ipynb)
3. [Transformer interview Q&A](transformers-end-to-end-interview-qna.md)

No separate notebook is created merely for symmetry. Weeks 04, 06, and 07 provide the hands-on progression.

## Revision checklist

- Can I draw a decoder block and annotate every residual-stream shape?
- Can I separate attention masks, loss masks, and padding behavior?
- Can I explain why a KV cache avoids recomputation without making generation parallel?
- Can I choose an architecture family and decoding method for a stated use case?

## Current QA status

This is the strongest canonical Transformer prose pair. It still needs char/byte precision, code-to-GQA alignment, source checks, notebook navigation, and correction of one quadratic-scaling analogy.

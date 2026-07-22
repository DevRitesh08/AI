# Week 04 — Self-Attention from Scratch

Previous: [Text representations](../03-text-representations-to-attention/README.md) · [Curriculum home](../README.md) · Next: [Transformers end to end](../05-transformers-end-to-end/README.md)

## Learning objectives

- Derive query, key, and value projections with explicit tensor shapes.
- Explain scaled dot-product attention as compatibility scoring followed by value mixing.
- Apply causal and padding masks before softmax.
- Extend one attention head to batched multi-head attention.
- Verify a from-scratch implementation against PyTorch behavior.

## Why this week exists

Week 03 produced position-aware hidden states `X:[B,T,D]` and a Boolean valid-token mask. Week 04 answers one precise question: how does an attention sublayer mix information across those `T` positions while preserving the batch and model-width contracts?

The week ends at the multi-head attention output projection. Residual paths, normalization, feed-forward networks, complete Transformer blocks, training/generation flow, KV caching, and modern variants belong to later weeks.

## Prerequisites

- Week 01 tensor shapes, broadcasting, matrix multiplication, dtype/device, and `train()` versus `eval()`.
- Week 02 learned affine projections and parameter shapes.
- Week 03 position-aware `X:[B,T,D]`, right padding, and valid-token masks.

## Topic order

1. Input and mask contracts.
2. Learned query, key, and value projections.
3. Query-key compatibility scores and `/sqrt(D_h)` scaling.
4. Stable softmax as normalized value-mixing weights.
5. Padding, causal, combined, and fully masked rows.
6. Batched single-head attention.
7. Multi-head split, transpose, concatenate, and output projection.
8. PyTorch parity, complexity, and failure diagnosis.
9. Explicit handoff to the complete Transformer block in Week 05.

## Canonical artifacts

- [Notes](self-attention-from-scratch-notes.md) — derivation, masks, multi-head shapes, API contracts, complexity, and debugging.
- [Self-attention lab](self-attention-from-scratch-lab.ipynb) — deterministic reference implementations and exact-weight PyTorch parity.
- [Interview guide](self-attention-from-scratch-interview-qna.md) — 22 answered AI-engineering questions plus rapid-fire checks.
- [Visual resources](VISUAL_RESOURCES.md) — seven original diagrams and two notebook plots.

## Runtime contract

- Use the existing shared `F:\CODES\AI_Complete\ai-env`; do not create or install another environment.
- CPU-safe, deterministic, and download-free.
- Execute top to bottom from a clean kernel; retain only compact outputs that verify mechanics.

## Reconciliation decision

The old lab's useful manual arithmetic has been retained in a batched, mask-aware implementation. Its duplicated preprocessing, unsupported model dimensions, unbatched helpers, probability/explanation overclaims, and incorrect scaling narration were replaced rather than carried forward.

The root donor `Transformers_Self_Attention_Part2.md` was deliberately retained during the Week 04 pass because its generation and KV-cache material belonged to Week 05. Week 05 has now reconciled that value in corrected form and retired the donor; the original remains recoverable from Git history and the safety tag.

## Revision checklist

- Can I derive the `[B,H,T,D_h]` shapes without guessing?
- Can I explain why score scaling controls variance and softmax saturation?
- Can I show why masking after softmax is incorrect?
- Can I distinguish a pedagogical random-projection demo from a trainable attention layer?

## Current QA status

Complete. The saved lab has 26 cells/16 code cells with unique IDs, sequential execution counts, zero errors, two inspected plots, and 16/16 final checks. Exact-weight maximum differences are `2.220e-16` for SDPA/MHA outputs and `1.110e-16` for per-head MHA weights; the deterministic signature is `29.0732881936`.

All seven SVGs parse, render at `1200×700`, carry accessible title/description metadata, and passed visual inspection. Repository-local links resolve with no broken targets.

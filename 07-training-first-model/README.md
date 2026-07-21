# Week 07 — Training the First Model

Previous: [Modern upgrades](../06-modern-transformer-upgrades/README.md) · [Curriculum home](../README.md)

**This is the hard stopping point for the current build.** Later syllabus topics are not created or auto-completed.

## Learning objectives

- Turn text into training and validation sequences for next-token prediction.
- Assemble a small decoder-only model from embeddings, attention, normalization, and feed-forward blocks.
- Write a safe training/evaluation loop with clear checkpoints and diagnostics.
- Overfit a tiny batch, detect invalid loss behavior, and separate training from generation.
- Understand the memory/runtime implications of sequence length, batch size, precision, and attention.

## Recommended order

1. [Small-model training notes](small-modern-llm-training-notes.md)
2. [Training lab](small-modern-llm-training-lab.ipynb)
3. [Training interview Q&A](small-modern-llm-training-interview-qna.md)

## Runtime and data expectations

The original notebook downloads Tiny Shakespeare and uses defaults that can require several gigabytes or many CPU hours. The canonical rebuild will provide an offline-safe data policy, a one-batch smoke test, small CPU defaults, opt-in larger profiles, controlled `data/` and `checkpoints/` paths, and explicit runtime estimates.

## Revision checklist

- Can I derive shifted next-token inputs/targets and cross-entropy shapes?
- Can I estimate the dominant attention-memory terms before launching training?
- Can I explain training/evaluation mode, gradient clipping, weight decay, scheduling, and checkpoint state?
- Can I distinguish a sampling problem from a training/data problem?
- Can I state what this small character model demonstrates and what it cannot establish about production LLMs?

## Current QA status

Conceptually strong but not runtime-verified. Safe profiles, deterministic evaluation, input validation, data/checkpoint paths, generation-device handling, and clean execution are pending.

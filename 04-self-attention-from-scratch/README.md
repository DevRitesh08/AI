# Week 04 — Self-Attention from Scratch

Previous: [Text representations](../03-text-representations-to-attention/README.md) · [Curriculum home](../README.md) · Next: [Transformers end to end](../05-transformers-end-to-end/README.md)

## Learning objectives

- Derive query, key, and value projections with explicit tensor shapes.
- Explain scaled dot-product attention as compatibility scoring followed by value mixing.
- Apply causal and padding masks before softmax.
- Extend one attention head to batched multi-head attention.
- Verify a from-scratch implementation against PyTorch behavior.

## Current artifact

- [Self-attention lab](self-attention-from-scratch-lab.ipynb)

Canonical notes and interview Q&A will be created only after the older cross-module donor note is reconciled. That donor remains untouched at the repository root because parts belong to Weeks 04–07 and several claims require correction.

## Revision checklist

- Can I derive the `[B,H,T,D_h]` shapes without guessing?
- Can I explain why score scaling controls variance and softmax saturation?
- Can I show why masking after softmax is incorrect?
- Can I distinguish a pedagogical random-projection demo from a trainable attention layer?

## Current QA status

The lab is a promising static base but lacks batch-aware masks, residual/norm context, framework parity, saved outputs, and clean execution evidence.

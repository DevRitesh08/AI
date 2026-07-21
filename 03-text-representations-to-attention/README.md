# Week 03 — Text Representations to Attention

Previous: [Neural networks](../02-neural-networks-from-scratch/README.md) · [Curriculum home](../README.md) · Next: [Self-attention](../04-self-attention-from-scratch/README.md)

## Learning objectives

- Distinguish characters, bytes, words, and subword tokens without categorical shortcuts.
- Explain token IDs, embedding lookup, and learned representation geometry.
- Track the shapes from tokenized text to position-aware vectors.
- Understand why attention needs both content representations and position information.
- Examine Hindi, English, and Hinglish tokenization as an engineering issue rather than decoration.

## Planned artifacts

- `text-representations-to-attention-notes.md`
- `text-representations-to-attention-interview-qna.md`
- `text-representations-to-attention-lab.ipynb`

The two current donor files remain at the repository root until their incorrect or duplicated sections are reconciled. The existing notebook has syntax errors, an out-of-order saved failure, unsafe allocations/downloads, and no attention implementation, so it is not linked as canonical material.

## Revision checklist

- Can I explain what a tokenizer guarantees—and what it does not?
- Can I derive embedding-table lookup shapes for a batch of sequences?
- Can I separate learned semantic geometry from random demonstration vectors?
- Can I compare absolute sinusoidal position information with the relative-position motivation used later?

## Current QA status

Canonical rebuild pending. No content is being fabricated merely to make the folder appear complete.

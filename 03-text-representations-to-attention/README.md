# Week 03 — Text Representations to Attention

Previous: [Neural networks](../02-neural-networks-from-scratch/README.md) · [Curriculum home](../README.md) · Next: [Self-attention](../04-self-attention-from-scratch/README.md)

## Why this week matters

A language model cannot operate on a Python string. It needs a documented path from raw Unicode text to discrete IDs, then from IDs to vectors that preserve content and position. Every choice in that path changes sequence length, vocabulary size, memory, multilingual behavior, and what the next layer can observe.

This week builds that input contract carefully. It ends with position-aware tensors ready for attention; Week 04 owns the query/key/value projections and attention calculation.

## Learning objectives

- Distinguish bytes, Unicode code points, grapheme clusters, words, and subword tokens without categorical shortcuts.
- Compare one-hot, bag-of-words, TF-IDF, and dense embeddings by information retained, shape, and cost.
- Explain a tokenizer as a pipeline and implement a tiny deterministic BPE learner without external downloads.
- Treat Hindi, English, and Hinglish tokenization as an empirical engineering question rather than decoration.
- Trace token IDs `[B,T]` through an embedding table `[V,D]` into vectors `[B,T,D]`.
- Explain distributional geometry, cosine similarity, projection limits, and corpus-dependent bias.
- Add and verify sinusoidal position signals while using permutation-equivariance precisely.
- State exactly what remains context-free and why a learned context mixer is needed next.

## Prerequisites

- Week 01 tensor shapes, matrix multiplication, indexing, and PyTorch basics.
- Week 02 trainable parameters, gradients, and learned representations.
- Basic logarithms and cosine similarity; both are reviewed where used.

## Topic order

1. Text units and Unicode boundaries.
2. Sparse baselines: one-hot, bag of words, and TF-IDF.
3. Tokenizer pipeline and granularity trade-offs.
4. BPE merge training, encoding, decoding, and coverage caveats.
5. Batching, special tokens, padding, truncation, and offsets.
6. Dense embedding lookup and one-hot equivalence.
7. Distributional geometry from a tiny local corpus.
8. Static-versus-contextual representation gap.
9. Absolute positional signals and the precise hand-off to attention.

## Learning artifacts

- [Concept notes](text-representations-to-attention-notes.md)
- [Interview Q&A](text-representations-to-attention-interview-qna.md)
- [Executable lab](text-representations-to-attention-lab.ipynb)
- [Visual resources and licenses](VISUAL_RESOURCES.md), with semantic assets under [`assets/`](assets/)

## Runtime contract

The canonical lab uses the existing shared `..\ai-env` environment. It is CPU-only, deterministic, download-free, and safe to run from a fresh kernel. No notebook cell installs packages or depends on a remote tokenizer or model.

## Scope boundary

Included: input text units, sparse representations, tokenization, embeddings, distributional geometry, padding/truncation at the ID level, and absolute position signals.

Deferred to Week 04: Q/K/V, score scaling, causal and padding **attention** masks, softmax attention weights, multi-head attention, and PyTorch attention parity. Deferred to Week 05: complete Transformer blocks, model families, generation, KV cache, and serving.

## Donor disposition

- `Transformers_Text_to_Attention.md`: its useful sequence and examples were retained in corrected form; the superseded root donor was retired after reconciliation.
- `from_text_to_attention.ipynb`: rebuilt rather than patched because it contained three syntax errors, install/download cells, a saved out-of-order `NameError`, large unsafe allocations, and no attention implementation; the donor was then retired.
- `Transformers_Self_Attention_Part2.md`: was retained through Weeks 03–04, then retired after Week 05 reconciled its remaining generation/cache value in corrected form.

All retired originals remain recoverable from Git history and tag `pre-curriculum-reorg-20260721`.

## Expected outcome

You should be able to inspect an unfamiliar tokenizer contract, predict representation shapes, explain what information each representation loses, implement embedding lookup and sinusoidal positions, and identify whether a text bug begins in Unicode handling, vocabulary coverage, truncation, IDs, embeddings, or missing context mixing.

## Revision checklist

- Can I distinguish a grapheme cluster from a code point and a UTF-8 byte?
- Can I explain what bag of words and TF-IDF retain—and why both lose order?
- Can I state what BPE guarantees, what depends on the base alphabet/fallback, and why pieces need not be morphemes?
- Can I derive `[B,T] → [B,T,D]` embedding lookup shapes and the `V×D` parameter count?
- Can I separate token IDs, token-table rows, static word vectors, and contextual hidden states?
- Can I explain why content-only self-attention is permutation-equivariant?
- Can I implement the sinusoidal equations without reversing the frequency direction or claiming guaranteed extrapolation?

## Current QA status

Complete. The lab was clean-executed in the existing environment with Python 3.12.10, PyTorch 2.6.0+cu124, NumPy 2.4.4, and Matplotlib 3.11.0. All 17 code cells have sequential saved execution counts, 72 executable assertions pass, three useful plots are retained, zero error outputs remain, and the final deterministic signature is `139.80972842`.

The 20-question interview guide has short, technical, and layman's answers for every question. Six original accessible SVGs were XML-validated and rendered at native size; two unmodified Creative Commons visuals have verified byte sizes and SHA-1 checksums. Cross-file links, source/visual records, and the Week 04 boundary passed the final review.

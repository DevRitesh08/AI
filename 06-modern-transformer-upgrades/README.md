# Week 06 — Modern Transformer Upgrades

Previous: [Transformers end to end](../05-transformers-end-to-end/README.md) · [Curriculum home](../README.md) · Next: [Training first model](../07-training-first-model/README.md)

## Learning objectives

- Compare LayerNorm and RMSNorm without treating either as universal.
- Explain RoPE's position-dependent rotations and cached-decoding offsets.
- Compare MHA, MQA, and GQA in shapes, parameters, cache memory, and quality trade-offs.
- Explain SwiGLU, pre-norm residual blocks, and optimized attention paths.
- Separate an educational implementation from production kernel behavior.

## Recommended order

1. [Modern-upgrades notes](modern-transformer-upgrades-notes.md)
2. [Component lab](modern-transformer-upgrades-lab.ipynb)
3. [Interview Q&A](modern-transformer-upgrades-interview-qna.md)

## Revision checklist

- Can I calculate KV-cache memory under MHA, MQA, and GQA assumptions?
- Can I explain why logical K/V repetition may erase memory benefits?
- Can I identify common RoPE pairing, layout, and offset bugs?
- Can I distinguish FlashAttention's IO savings from a change in dense-attention arithmetic?

## Current QA status

Strong static foundation. Missing work includes an actual cache, controlled MHA/MQA/GQA comparison, device-safe buffers, optimized SDPA comparison, cell IDs, and clean execution evidence. MLA/DSA are not auto-added because they are outside the approved boundary/clarified scope.

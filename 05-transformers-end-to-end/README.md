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
3. Review the [visual resources](VISUAL_RESOURCES.md)
4. [Transformer interview Q&A](transformers-end-to-end-interview-qna.md)

No separate notebook is created merely for symmetry. Weeks 04, 06, and 07 provide the hands-on progression.

## Week 05 ownership

This week assembles the pieces into one **vanilla Transformer system**:

- residual stream, LayerNorm, feed-forward network, dropout, and block ordering;
- the stack-to-logits path, masks, architecture families, and decoding controls;
- teacher-forced parallel computation versus sequential generation;
- layer-wise KV-cache validity, layout, memory, prefill/decode metrics, and correctness checks.

Use [Week 03](../03-text-representations-to-attention/README.md) for tokenization/embedding mechanics and [Week 04](../04-self-attention-from-scratch/README.md) for the full attention derivation. Week 06 owns RMSNorm, RoPE, MQA/GQA, SwiGLU, and optimized attention paths. Week 07 owns data preparation, loss implementation, optimization, evaluation, checkpointing, and the runnable first-model training loop.

## Revision checklist

- Can I draw a decoder block and annotate every residual-stream shape?
- Can I separate attention masks, loss masks, and padding behavior?
- Can I explain why a KV cache avoids recomputation without making generation parallel?
- Can I choose an architecture family and decoding method for a stated use case?

## Current QA status

Complete. The rebuilt 4,146-word notes, 24-question interview guide, visual manifest, and eight accessible original SVGs pass local-link, structure, source, arithmetic, XML, native-render, and visual-inspection checks. The reconciled root donor was retired only after its useful generation/cache material was incorporated in corrected form. No Week 06 implementation or Week 07 training loop was added.

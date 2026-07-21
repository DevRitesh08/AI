# Week 02 — Neural Networks from Scratch

Previous: [Tensors and PyTorch](../01-tensors-and-pytorch/README.md) · [Curriculum home](../README.md) · Next: [Text representations](../03-text-representations-to-attention/README.md)

## Why this week matters

This week turns PyTorch operations into a trainable model you can derive, implement, and debug. The goal is not to memorize framework calls: it is to understand exactly how an affine layer, nonlinearity, loss, gradient, and optimizer update fit together.

## Prerequisites

- Week 01 tensor shapes, broadcasting, matrix multiplication, and autograd.
- Basic derivatives and the chain rule; the required pieces are reviewed in the notes.

## Learning objectives

- Express a neuron and dense layer as affine transformations plus nonlinearities.
- Explain why stacked linear layers collapse into one linear map.
- Solve XOR with a hidden representation and distinguish capacity from optimization failure.
- Pair logits, activations, targets, and losses correctly.
- Derive backpropagation and verify gradients numerically.
- Map a NumPy implementation to an equivalent PyTorch model.

## Recommended order

1. [Neural-network notes](neural-networks-from-scratch-notes.md)
2. [From-scratch lab](neural-networks-from-scratch-lab.ipynb)
3. [Interview Q&A](neural-networks-from-scratch-interview-qna.md)
4. [Visual resources](VISUAL_RESOURCES.md)

## Expected outcome

By the end, you should be able to implement a two-layer classifier in NumPy, derive its gradients, verify them numerically, transfer identical parameters into PyTorch, and diagnose whether a failed XOR run reflects model capacity, optimization, data, or code.

## Runtime expectations

The lab is download-free and intentionally CPU-only. A clean top-to-bottom run in the existing shared `..\ai-env` environment took 16.6 seconds wall time (5.49 seconds inside the kernel) with Python 3.12.10, NumPy 2.4.4, PyTorch 2.6.0+cu124, and Matplotlib 3.11.0. All 14 code cells and 12 final verification checks passed.

## Revision checklist

- Can I track every tensor shape through a two-layer network?
- Can I derive the local derivatives and reverse accumulation order?
- Can I explain why two hidden units can represent XOR?
- Can I choose a correct output/loss pairing for regression, binary, multilabel, and multiclass tasks?
- Can I design a one-factor-at-a-time training experiment and overfit one tiny batch as a debugging test?

## Current QA status

Complete for the current curriculum pass. The canonical notes, 24-question interview guide, six original diagrams, visual manifest, and clean-executed notebook passed content, math, link, asset, and runtime QA. The superseded misspelled note and six untrusted images were retired after reconciliation and remain recoverable from Git tag `pre-curriculum-reorg-20260721`.

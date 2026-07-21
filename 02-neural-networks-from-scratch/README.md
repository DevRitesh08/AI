# Week 02 — Neural Networks from Scratch

Previous: [Tensors and PyTorch](../01-tensors-and-pytorch/README.md) · [Curriculum home](../README.md) · Next: [Text representations](../03-text-representations-to-attention/README.md)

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

## Runtime expectations

The current lab is not yet safe to run as canonical material. Its derivative, update ordering, XOR-capacity conclusion, and experiment controls must be corrected first.

## Revision checklist

- Can I track every tensor shape through a two-layer network?
- Can I derive the local derivatives and reverse accumulation order?
- Can I explain why two hidden units can represent XOR?
- Can I choose a correct output/loss pairing for regression, binary, multilabel, and multiclass tasks?
- Can I design a one-factor-at-a-time training experiment and overfit one tiny batch as a debugging test?

## Current QA status

Critical notebook fixes pending. The misspelled legacy note and six image files remain at the repository root as an untouched migration-hold bundle until unique content is reconciled.

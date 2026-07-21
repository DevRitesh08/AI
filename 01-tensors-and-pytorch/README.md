# Week 01 — Tensors and PyTorch Foundations

Previous: [Orientation](../00-orientation-ai-history/README.md) · [Curriculum home](../README.md) · Next: [Neural networks](../02-neural-networks-from-scratch/README.md)

## Why this week matters

Most deep-learning bugs are not mysterious model failures. They are shape, dtype, device, gradient-state, or data-contract failures. This week builds the vocabulary needed to inspect those failures directly.

## Learning objectives

- Read tensor shapes, axes, strides, dtypes, devices, layouts, and gradient state.
- Predict matrix-multiplication, reduction, and broadcasting results before running code.
- Distinguish a view, reshape, copy, clone, and detached tensor.
- Explain how PyTorch records operations and computes gradients.
- Build and debug a small `nn.Module` training loop.

## Prerequisites

- Basic Python, lists, functions, and loops.
- Basic algebra; matrix notation is introduced as it is used.

## Recommended order

1. [Tensors and PyTorch notes](tensors-and-pytorch-notes.md)
2. [Hands-on lab](tensors-and-pytorch-lab.ipynb)
3. [Interview Q&A](tensors-and-pytorch-interview-qna.md)
4. [Visual resources and licensing](VISUAL_RESOURCES.md)

## Runtime expectations

The canonical lab is download-free and has a CPU-safe profile. It was executed top to bottom with the shared `..\ai-env` environment using Python 3.12.10, PyTorch 2.6.0+cu124, NumPy 2.4.4, and Matplotlib 3.11.0. The clean run completed all 14 code cells and the final verification cell reported `PASS`.

## Revision checklist

- Can I derive the output shape of `matmul`, broadcasting, reductions, and head splitting?
- Can I explain why `transpose` can make a tensor non-contiguous?
- Do I know when `view`, `reshape`, `expand`, `repeat`, `clone`, and `detach` differ?
- Can I diagnose dtype/device mismatches and missing or accumulated gradients?
- Can I explain the roles of `train()`, `eval()`, no-gradient mode, parameters, and buffers?

[Previous: Orientation](../00-orientation-ai-history/README.md) · [Curriculum home](../README.md) · [Notes](tensors-and-pytorch-notes.md) · [Lab](tensors-and-pytorch-lab.ipynb) · [Interview guide](tensors-and-pytorch-interview-qna.md) · [Visual resources](VISUAL_RESOURCES.md) · [Next: Neural networks](../02-neural-networks-from-scratch/README.md)

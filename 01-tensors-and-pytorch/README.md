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

## Runtime expectations

The canonical lab will remain download-free and use a CPU-safe profile. It is currently under revision and must not be considered verified until a clean-kernel run is recorded in the QA report.

## Revision checklist

- Can I derive the output shape of `matmul`, broadcasting, reductions, and head splitting?
- Can I explain why `transpose` can make a tensor non-contiguous?
- Do I know when `view`, `reshape`, `expand`, `repeat`, `clone`, and `detach` differ?
- Can I diagnose dtype/device mismatches and missing or accumulated gradients?
- Can I explain the roles of `train()`, `eval()`, no-gradient mode, parameters, and buffers?

## Current QA status

Active rebuild. The existing notes and guide are strong foundations; the notebook needs additional storage, dtype/device, detach, inference, assertion, and execution coverage.

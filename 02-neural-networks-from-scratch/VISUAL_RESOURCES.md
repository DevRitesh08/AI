# Week 02 Visual Resources

[Previous: Tensors and PyTorch](../01-tensors-and-pytorch/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Notes](neural-networks-from-scratch-notes.md) · [Lab](neural-networks-from-scratch-lab.ipynb) · [Interview guide](neural-networks-from-scratch-interview-qna.md) · [Next: Text representations](../03-text-representations-to-attention/README.md)

All six standalone diagrams are original repository assets. They contain no external images, scripts, or dependencies and were created specifically to match the notation used in this module.

| Visual | Concept explained | Local filename / source | Intended placement | License or recreation status | Selection reason |
|---|---|---|---|---|---|
| Affine neuron then activation | Separates (z=x^\top w+b) from (a=\phi(z)), including the batched form | [`assets/neuron-affine-activation.svg`](assets/neuron-affine-activation.svg) | Notes §1 | Original; no external source | Prevents the common mistake of treating bias or activation as part of matrix multiplication. |
| Dense-layer shapes | Shows `[B,D_in] @ [D_in,D_out] + [D_out] → [B,D_out]` | [`assets/dense-layer-shapes.svg`](assets/dense-layer-shapes.svg) | Notes §1 | Original | Makes the contracted and preserved dimensions visible at a glance. |
| XOR hidden space | Shows two ReLU mismatch features and the now-linear hidden-space boundary | [`assets/xor-hidden-space.svg`](assets/xor-hidden-space.svg) | Notes §3 | Original | Distinguishes representational capacity from whether optimization finds the construction. |
| Backpropagation computation graph | Connects forward values, local derivatives, and reverse accumulation | [`assets/backprop-computation-graph.svg`](assets/backprop-computation-graph.svg) | Notes §5 | Original | Makes the chain rule and parameter-gradient destinations explicit. |
| One training iteration | Places gradient clearing, forward, scalar loss, backward, update, and validation in the correct order | [`assets/training-loop.svg`](assets/training-loop.svg) | Notes §0 | Original | Prevents stale-gradient and update-before-backward mistakes. |
| Train/validation curves | Contrasts a healthy fit, overfitting, and underfitting | [`assets/train-validation-curves.svg`](assets/train-validation-curves.svg) | Notes §9 | Original | Encourages paired interpretation instead of diagnosing from training loss alone. |
| XOR geometry and MSE history | Target geometry and deterministic from-scratch training curve | Generated and retained inside [`neural-networks-from-scratch-lab.ipynb`](neural-networks-from-scratch-lab.ipynb) | Lab §4 | Notebook-generated original plot | Connects the non-separable inputs to observed optimization progress. |
| Controlled learning-rate diagnostic | Three learning rates with all other experimental factors held fixed | Generated and retained inside [`neural-networks-from-scratch-lab.ipynb`](neural-networks-from-scratch-lab.ipynb) | Lab §8 | Notebook-generated original plot | Demonstrates evidence-based diagnosis without claiming a universal best rate. |

## Visual QA record

- Each SVG is `1200×700` with `viewBox="0 0 1200 700"`.
- Each SVG includes `<title>`, `<desc>`, `role="img"`, and `aria-labelledby` metadata.
- All six parsed as XML and were rendered to PNG for a visual layout check on 2026-07-21.
- The training-loop return label was repositioned after the first render exposed an overlap; the corrected render is legible.

[Previous: Tensors and PyTorch](../01-tensors-and-pytorch/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Notes](neural-networks-from-scratch-notes.md) · [Lab](neural-networks-from-scratch-lab.ipynb) · [Interview guide](neural-networks-from-scratch-interview-qna.md) · [Next: Text representations](../03-text-representations-to-attention/README.md)

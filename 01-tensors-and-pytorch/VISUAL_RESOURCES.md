# Week 01 Visual Resources

[Previous: Orientation](../00-orientation-ai-history/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Notes](tensors-and-pytorch-notes.md) · [Lab](tensors-and-pytorch-lab.ipynb) · [Interview guide](tensors-and-pytorch-interview-qna.md) · [Next: Neural networks](../02-neural-networks-from-scratch/README.md)

This manifest records why each visual exists and whether it is original or reused. A visual is included only when it helps reconstruct the underlying tensor mechanism.

| Concept | Visual or source | Intended placement | License / recreation status | Why selected |
|---|---|---|---|---|
| Tensor contract | Original Mermaid hub-and-spoke map of shape, stride, dtype, device, layout, and graph state | Notes, tensor-contract section | Original repository diagram | Keeps six independent metadata checks visible without implying a mandatory order. |
| Shape pipeline | Original Mermaid transformation flow | Notes, shapes section | Original repository diagram | Makes axis-preserving versus axis-changing operations visible. |
| Matrix transformations | Notebook-generated rotation/reflection plot | Lab, matrix operations | Generated locally by canonical code | Connects matrix multiplication to a geometric result and a numerical assertion. |
| Broadcasting | Original Mermaid valid-versus-accidental expansion | Notes, broadcasting section | Original repository diagram | Shows right alignment and the dangerous `[4,1]` with `[4]` → `[4,4]` case side by side. |
| Backpropagation paths | [`assets/backpropagation-layer-derivatives.svg`](assets/backpropagation-layer-derivatives.svg) | Notes, autograd section | Andreas Maier, Christopher Syben, Tobias Lasser, and Christian Riess; [Wikimedia source](https://commons.wikimedia.org/wiki/File:Back_Propagation_Example.svg); [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); accessed 2026-07-21; unmodified local copy | Clearly separates the forward evaluation path from reverse derivative flow across layers. |
| Canonical optimizer-step order | Original Mermaid training loop | Notes, `nn.Module` section | Original repository diagram | Places gradient clearing, forward, loss, backward, optional clipping, and the optimizer step in one consistent order; evaluation state is explained separately in prose and code. |

## Integrity record

- External SVG filename: `backpropagation-layer-derivatives.svg`
- Published and local byte size: 275,350 bytes
- Published and locally verified SHA-1: `b4a2bddfcbc307d8140f621cc4a8fbadd073040e`
- The source file was localized to avoid a fragile hotlink; its contents were not modified.
- The source SVG predates this course's accessibility convention and lacks ARIA metadata. Its Markdown embedding supplies descriptive alt text; the raw file remains unmodified so its verified checksum and attribution stay intact.

[Previous: Orientation](../00-orientation-ai-history/README.md) · [Curriculum home](../README.md) · [Module guide](README.md) · [Notes](tensors-and-pytorch-notes.md) · [Lab](tensors-and-pytorch-lab.ipynb) · [Interview guide](tensors-and-pytorch-interview-qna.md) · [Next: Neural networks](../02-neural-networks-from-scratch/README.md)

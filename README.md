# AI Engineering Foundations

This repository is a compact, implementation-led path from AI history to training a small decoder-only language model. It is designed for understanding, revision, notebook practice, and technical interviews.

The active build deliberately stops after **Week 07 — Training First Model**. Later topics from the supplied syllabus remain visible in the [coverage matrix](00_Project_Control/COVERAGE_MATRIX.md), but they are not created or auto-completed in this pass.

## Recommended learning path

| Order | Module | Main outcome | Current status |
|---:|---|---|---|
| 00 | [AI history and foundations](00-orientation-ai-history/README.md) | Place neural networks and Transformers in the wider AI timeline | Complete |
| 01 | [Tensors and PyTorch](01-tensors-and-pytorch/README.md) | Track shapes, storage, devices, operations, and autograd | Complete |
| 02 | [Neural networks from scratch](02-neural-networks-from-scratch/README.md) | Derive the forward pass, loss, backpropagation, and optimization | Complete |
| 03 | [Text representations to attention](03-text-representations-to-attention/README.md) | Connect tokenization, embeddings, and position information | Complete |
| 04 | [Self-attention from scratch](04-self-attention-from-scratch/README.md) | Implement Q/K/V, masking, and multi-head attention | Notebook QA pending |
| 05 | [Transformers end to end](05-transformers-end-to-end/README.md) | Follow the complete path from tokens to autoregressive generation | Canonical prose selected; QA pending |
| 06 | [Modern Transformer upgrades](06-modern-transformer-upgrades/README.md) | Understand RMSNorm, RoPE, GQA, SwiGLU, and cache trade-offs | Strong base; QA pending |
| 07 | [Training the first model](07-training-first-model/README.md) | Train, debug, evaluate, and sample from a small decoder model | Runtime-safety work pending |

## Prerequisites

- Comfortable reading basic Python.
- High-school algebra and a willingness to track matrix shapes.
- No prior deep-learning framework experience is assumed.

Weeks are ordered by dependency. If tensors already feel natural, skim Week 01's notes but still complete its shape, broadcasting, and autograd checks before starting the neural-network lab.

## How to study a module

1. Read its `README.md` for objectives and prerequisites.
2. Work through the notes without skipping shape annotations or failure modes.
3. Run the lab from a clean kernel when the module is marked executable.
4. Answer the interview questions aloud before reading the full answer.
5. Use the revision checklist to identify what needs another pass.

The writing style is technical first. Short intuition and selective Indian-context examples—UPI flows, railway reservations, cricket sequences, kirana batches, or multilingual text—are used only when they preserve the real mechanism.

## Environment status

Use the existing shared environment at `..\ai-env`; do not create another environment inside this repository. From this folder in PowerShell:

```powershell
..\ai-env\Scripts\Activate.ps1
```

Weeks 01–03 were clean-executed with the shared environment; the latest Week 03 run used Python 3.12.10, PyTorch 2.6.0+cu124, NumPy 2.4.4, Matplotlib 3.11.0, nbformat 5.10.4, and nbclient 0.11.0. CUDA was available, while the canonical default remains CPU-safe. Treat each later notebook's status label literally until its own clean-run evidence is recorded.

Canonical notebooks will use:

- relative paths only;
- fixed seeds where meaningful;
- small CPU-safe defaults;
- explicit device and dtype handling;
- assertions for important shapes and invariants;
- no package installation hidden inside notebook cells.

## Project controls

- [Master plan](00_Project_Control/MASTER_PLAN.md)
- [Inventory and migration record](00_Project_Control/INVENTORY.md)
- [Full syllabus coverage matrix](00_Project_Control/COVERAGE_MATRIX.md)
- [Current progress](00_Project_Control/PROGRESS.md)
- [QA findings](00_Project_Control/QA_REPORT.md)
- [Sources and visual licenses](00_Project_Control/SOURCES.md)
- [Writing and notebook conventions](00_Project_Control/STYLE_GUIDE.md)
- [Change history](00_Project_Control/CHANGELOG.md)

The Git safety tag `pre-curriculum-reorg-20260721` preserves the repository state from before structural migration.

# Orientation — AI History and Foundations

[Curriculum home](../README.md) · [Companion notes](ai-history-and-foundations-notes.md) · [Interview guide](ai-history-and-foundations-interview-qna.md) · [Next: Tensors and PyTorch →](../01-tensors-and-pytorch/README.md)

## Purpose

This unit gives you the map before the mathematics. It explains what AI systems do, how rules and learned models differ, why several research traditions coexist, and how to evaluate a model as part of a real system. Later weeks own the implementation details.

## Learning objectives

By the end, you should be able to:

- distinguish AI, machine learning, deep learning, generative AI, foundation models, LLMs, and complete AI systems without forcing them into one misleading ladder;
- compare symbolic rules, statistical learning, neural representation learning, and hybrid systems;
- explain selected AI milestones as interacting dependencies rather than an inevitable sequence of replacements;
- distinguish training from inference, training fit from generalization, and a model from a deployed AI system;
- frame an AI problem around a decision, data, objective, evaluation, constraints, and failure costs;
- explain why fluent output is not automatically correct, safe, or useful; and
- describe how Orientation supports Weeks 01–07 without prematurely teaching their mechanics.

![Dependency roadmap from Orientation through tensors, neural networks, text representations, self-attention, Transformers, modern upgrades, and training the first model in Week 07](assets/orientation-week07-roadmap.svg)

*The order is pedagogical: each unit supplies concepts or mechanics the next unit assumes. Week 07 is the explicit stopping boundary for this build.*

## Prerequisites

- Comfort reading simple tables and diagrams.
- No calculus, PyTorch, or notebook setup is required here.
- Curiosity about how AI moved from explicit programs to systems that also learn from data.

## Recommended order

1. Read [AI History and Foundations](ai-history-and-foundations-notes.md).
2. Explain the three mental models—paradigms, lifecycle, and curriculum dependencies—without looking.
3. Work through the [Orientation Interview Guide](ai-history-and-foundations-interview-qna.md) aloud.
4. Continue to [Week 01: Tensors and PyTorch](../01-tensors-and-pytorch/README.md).

## Why there is no notebook

Orientation is a vocabulary, history, problem-framing, and evaluation unit. A notebook here would add ceremony without testing a distinct coding skill. Hands-on work starts in Week 01 using the existing shared environment at `F:\CODES\AI_Complete\ai-env`.

## Unit boundary

This unit previews representation learning, attention, Transformers, and model training only at roadmap depth. Equations, implementations, and architecture trade-offs belong to Weeks 03–07. Agent frameworks, RAG, fine-tuning projects, and later syllabus topics are outside the approved build boundary.

## Completion check

- Can I choose among a rule, classical ML model, neural model, or hybrid for a concrete problem and justify the choice?
- Can I explain why AlexNet was an inflection point without calling it the birth of deep learning?
- Can I distinguish a training objective, an offline metric, and a product outcome?
- Can I design a deployment-relevant split and identify leakage?
- Can I name at least three ways an apparently strong offline model can fail in production?
- Can I explain the path from tensors to training a small model in Week 07?

## Deliverables

| Artifact | Role |
|---|---|
| [AI History and Foundations](ai-history-and-foundations-notes.md) | Canonical conceptual notes, timeline, engineering lifecycle, and Week 01–07 roadmap |
| [Orientation Interview Guide](ai-history-and-foundations-interview-qna.md) | Recurring foundation and ML-engineering questions with layered answers and recall hooks |
| [Visual resources](VISUAL_RESOURCES.md) | Original accessible diagrams, their teaching purpose, and provenance record |

[Curriculum home](../README.md) · [Companion notes](ai-history-and-foundations-notes.md) · [Interview guide](ai-history-and-foundations-interview-qna.md) · [Next: Tensors and PyTorch →](../01-tensors-and-pytorch/README.md)

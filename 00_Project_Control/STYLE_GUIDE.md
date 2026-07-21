# Curriculum Style Guide

## Purpose

This is the writing, code, visual, and interview-preparation contract for the repository. It preserves the strongest qualities of the existing Transformer and modern-LLM material while making the entire curriculum consistent.

## House voice

Use this order whenever it improves understanding:

1. **Technical truth:** define the concept precisely, including shape, equation, mechanism, or constraint.
2. **High-recall intuition:** compress the idea into a mental model the learner can retrieve under pressure.
3. **Desi connection:** use a short Indian-context example only when it maps accurately to the mechanism.
4. **Engineering consequence:** explain where the choice helps, fails, costs memory/latency, or changes implementation.
5. **Interview follow-up:** test the nearest misconception, trade-off, derivation, or debugging scenario.

The desi touch is a memory aid, not a substitute for the technical explanation. Keep it selective and varied. Useful domains include UPI routing, IRCTC/railway reservations, multilingual Hindi–English text, cricket score context, kirana inventory, apartment-society access, delivery addresses, and bandwidth-constrained devices. Do not force a food analogy into every section, stereotype people, or imply that a loose analogy proves the mechanism.

Example pattern:

> **Technical:** causal masking sets disallowed future-token logits to negative infinity before softmax.
>
> **Recall:** the current token can read its diary up to today, not tomorrow's page.
>
> **Desi intuition:** while predicting the next ball in a cricket commentary stream, the model may use earlier balls but not the future scorecard.
>
> **Check:** what goes wrong if masking happens after softmax?

## Learner-facing note structure

Use the structure only where each section adds value; avoid mechanical repetition.

```text
# Topic
## Why this matters
## Learning goals
## Prerequisites
## Core mechanism
## Shapes and equations
## Worked example
## Implementation
## Failure modes and debugging
## Engineering trade-offs
## High-recall summary
## Interview checkpoints
## Further reading
```

Every note should begin with scope and prerequisites, define unfamiliar notation before use, and finish with a concise mental model plus links to its companion notebook and interview guide. Companion files must link back to the note.

Do not include meta-provenance such as “enhanced from your slides,” “back to slides,” “from the supplied images,” instructor commentary, or process history in learner-facing material.

## Naming and navigation

- Use numeric module prefixes and lowercase kebab case for curriculum folders.
- Use `<topic>-notes.md`, `<topic>-interview-qna.md`, and `<topic>-lab.ipynb` for canonical learning artifacts.
- Put module-specific visuals in `assets/` and name them semantically, such as `causal-mask-before-softmax.svg`.
- Avoid generic names such as `image.png`, spaces in new paths, and misleading format folders such as `HTML/` containing Markdown.
- Use relative repository links inside Markdown; validate every link after moves.
- Include previous, next, module index, notes, interview guide, and notebook navigation where relevant.

## Technical writing rules

- Prefer precise claims over slogans and qualify architecture-specific behavior.
- Separate invariants from common defaults. “Often used” is not “always required.”
- Distinguish an illustrative number from a verified model specification.
- State tensor shapes at important transitions.
- Explain not only what a method does but why it works, when it fails, and what it costs.
- Mark optional or advanced material explicitly.
- Define overloaded abbreviations at first use and record unresolved meanings in project control.
- Avoid claims about proprietary model internals unless backed by a reliable public source.
- Avoid categorical rankings such as “best activation” without a task, constraint, and evidence.
- Use direct, compact prose; emojis may appear rarely as navigational cues, never as a substitute for structure.

## Mathematical notation

Use consistent symbols unless a cited paper requires otherwise:

| Symbol | Meaning |
|---|---|
| `B` | batch size |
| `T` | sequence length |
| `D` or `d_model` | model width |
| `H` | number of query heads |
| `H_kv` | number of key/value heads |
| `D_h` | per-head dimension |
| `V` | vocabulary size |
| `L` | number of layers |
| `Q`, `K`, `V` | query, key, and value tensors; explain the collision with vocabulary symbol in context |

- Use valid Markdown math delimiters consistently.
- Give both the scalar intuition and vectorized expression when a derivation is interview-relevant.
- Annotate dimensions beside equations or in the following line.
- Check probability examples numerically; displayed softmax weights must sum to approximately one.
- State simplifying assumptions in complexity formulas. For example, distinguish per-layer KV-cache bytes from total-model bytes.

## Python and notebook standards

- A notebook must run top to bottom from a clean kernel.
- Pin or bound dependencies in the repository environment specification.
- Record Python and important library versions used for QA.
- Set explicit random seeds where deterministic behavior is expected.
- Select device explicitly and keep every tensor/module on the same device.
- Avoid hidden global state; pass important state through functions or objects.
- Add type hints to reusable functions and short docstrings where behavior is not obvious.
- Assert shapes, masks, probability sums, and key invariants.
- Include a deliberately failing or contrasting example when it teaches a common bug.
- Put masks on attention logits before softmax.
- Use safe, fast default profiles. Long downloads or training runs must be opt-in and clearly estimated.
- Do not install packages from a notebook cell in the canonical version.
- Do not depend on a working directory outside the module; resolve local paths robustly.
- Separate training, evaluation, and generation modes; avoid consuming training RNG during evaluation when comparisons matter.
- Retain only small, pedagogically useful outputs. Clear noisy logs and accidental tracebacks.
- Add cell IDs, useful Markdown narration, and a final verification cell.
- Never claim a notebook was executed unless clean execution evidence was produced in the current environment.

## Visual standards

A visual must answer a specific learning question. Prefer, in order:

1. an original Mermaid diagram for flows, architecture, or state transitions;
2. an original SVG/PNG for layouts that Mermaid cannot express clearly;
3. a sourced external visual only when its license and attribution are documented.

Every visual needs:

- a semantic filename;
- concise alt text describing its teaching point;
- an introduction in the surrounding prose and an explanation after it;
- legible labels at normal Markdown viewing size;
- consistent symbols and tensor shapes;
- creator, source URL, license, and access date in `SOURCES.md` when external.

Do not use blurry slide crops, visible cursor captures, decorative generated artifacts, misleading notation, or an image whose source/license cannot be established. Remote images should be localized only when licensing permits; otherwise recreate the concept originally.

## Interview-guide format

Organize questions from foundations to implementation, debugging, systems trade-offs, and design. Use this response pattern:

```text
## Qn. Question

**Short answer:** one interview-ready sentence.

**Build the answer:** the precise mechanism, equation, or trade-off.

**Intuition / desi hook:** one accurate memory aid when helpful.

**Common trap:** the tempting but wrong answer.

**Likely follow-up:** a harder adjacent question.

**Implementation check:** a shape, code, or debugging prompt when relevant.
```

Not every answer needs all six labels. The short answer and technical build-out are mandatory; use the rest when they add signal. Include answers, not question lists. Favor questions that reveal whether the candidate can:

- derive or reason from first principles;
- track shapes and complexity;
- compare alternatives under constraints;
- diagnose incorrect code or evaluation;
- connect training behavior to production systems;
- identify uncertainty instead of inventing facts.

## Source and citation rules

- Prefer original papers, official documentation, standards, model cards, and primary engineering reports.
- Use reputable secondary explanations for intuition, not as the sole support for a contested technical claim.
- Place citations beside the claim they support and record reusable sources in `SOURCES.md`.
- Record an access date for web sources.
- Do not cite a search-results page.
- Do not copy long passages or diagrams without permission; paraphrase and create original explanations.
- Treat every unsourced proprietary-model parameter count, layer count, head count, or architecture detail as unverified.

## Quality bar

Before a module is marked complete, verify:

- conceptual accuracy and appropriate qualifications;
- equations, tensor shapes, and complexity statements;
- code syntax and clean execution;
- link and image resolution;
- source quality and visual licensing;
- absence of avoidable duplication and contradictory canonical claims;
- useful desi intuition without loss of precision;
- interview coverage of explanation, implementation, failure modes, and trade-offs;
- reciprocal navigation among notes, notebook, and interview guide.

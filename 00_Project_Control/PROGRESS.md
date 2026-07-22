# Curriculum Rebuild Progress

## Current checkpoint

| Field | State |
|---|---|
| Active phase | Phase 3/4 — sequential canonicalization and notebook QA |
| Phase status | Paused at a completed Week 04 checkpoint |
| Active teaching module | None; Orientation and Weeks 01–04 are complete |
| Working branch | `codex/curriculum-audit` |
| Audited base commit | `7b3269f` |
| Original content modified in Phase 1 | No |
| Approved build boundary | Orientation through Week 07 `Training first model`; later topics are audit-only backlog |
| Next authorized action | When the user says “continue,” begin the Week 05 re-audit before changing its teaching content |

## Phase 1 checklist

| Audit item | Status | Evidence |
|---|---|---|
| Read user execution specification | Done | Requirements recorded across the control files. |
| Read and interpret syllabus image | Done | Orientation + Modules 01–20 + Projects 01–04 mapped, with calendar inference disclosed. |
| Confirm Git state and create audit branch | Done | `codex/curriculum-audit`, base `7b3269f`. |
| Recursively inventory repository | Done | 34 non-Git files and two empty directories recorded in `INVENTORY.md`. |
| Audit all Markdown | Done | 15 files, approximately 53,998 words. |
| Audit all notebooks statically | Done | Six notebooks inspected at JSON/cell/Python-syntax level. |
| Audit all local images and remote visual references | Done | Six local PNGs plus referenced remote visuals reviewed. |
| Check relative/external links | Done | Valid relative links resolved; external reachability limitations recorded. |
| Map coverage and design target structure/QA gates | Done | See `COVERAGE_MATRIX.md`, `MASTER_PLAN.md`, `STYLE_GUIDE.md`, and `QA_REPORT.md`. |

**Phase 1 audit completion:** 9/9 checklist items (100%).

This percentage covers the audit only. It is not a claim that the curriculum has been rebuilt.

## Active-scope curriculum completion

| Deliverable group | Complete | Total | Percentage |
|---|---:|---:|---:|
| Active teaching units, including orientation | 5 | 8 | 62.5% |
| Later syllabus modules/projects authorized for authoring | 0 | 0 | Not in scope |

Orientation and Weeks 01–04 are complete. Existing material in Weeks 05–07 remains “QA pending” until its own canonical/source/visual/runtime gates pass.

## Completed actions

- Preserved the original repository contents during the audit.
- Established a dedicated audit branch.
- Classified every discovered file by teaching role and probable destination.
- Identified canonical candidates, legacy overlaps, contradictions, notebook failures, asset risks, and syllabus gaps.
- Verified all syntactically valid relative Markdown links.
- Recorded a proposed folder structure without creating it.
- Defined the desi-but-technical house style and interview format.
- Defined the exact Module 01 implementation sequence and stop/checkpoint rules.
- Created the required persistent project-control documents.
- Created and verified Git safety tag `pre-curriculum-reorg-20260721` at the pre-reorganization state.
- Created the root roadmap and only the approved Orientation–Week 07 module structure.
- Moved canonical candidates with Git history. The neural legacy bundle was retired after Week 02 reconciliation; the Week 03-only Transformer donors were retired after Week 03 reconciliation; the self-attention donor remains at the root for Weeks 04–05.
- Repaired relative links affected by notebook renames and the Week 05 → Week 06 cross-link.
- Rebuilt Week 01 notes around the tensor contract, storage semantics, shape operations, broadcasting, dtype/device rules, autograd, module state, and reproducibility.
- Expanded Week 01 to 18 answered interview questions with technical and layman's explanations.
- Rebuilt and clean-executed the Week 01 lab in the existing shared `F:\CODES\AI_Complete\ai-env` environment; all 14 code cells and the final verification passed.
- Localized and checksum-verified the CC BY 4.0 backpropagation SVG and documented every Week 01 visual.
- Rebuilt Week 02 notes, 24-question interview guide, and lab around affine layers, nonlinear capacity, XOR, stable loss contracts, shape-aware backpropagation, initialization, optimization, generalization, and fair debugging experiments.
- Clean-executed Week 02 in the existing shared environment: 14/14 code cells, 12/12 final checks, 100% NumPy/PyTorch XOR accuracy, and exact logits/loss parity.
- Added and visually rendered six original accessible Week 02 SVGs.
- Retired the reconciled misspelled neural note and six untrusted root PNGs; they remain recoverable from the safety tag.
- Rebuilt Orientation into a sourced, non-teleological history and AI-engineering map with clear rules-versus-learning, training-versus-inference, generalization, evaluation, lifecycle, and reliability boundaries.
- Rebuilt the Orientation interview guide into 20 recurring foundation/workflow questions with complete short, technical, layman, trap, and follow-up layers; retained seven selective desi recall hooks and 14 implementation checks.
- Added four original accessible Orientation SVGs and a visual manifest; parsed and rendered every SVG at native size, then corrected chronology, retraining-loop, scope, and clipping issues found during independent review.
- Verified the Orientation completion gate: zero broken local links, one clean H1 hierarchy, no detailed post-Week-07 terms, four valid accessible SVGs, and clean diff whitespace.
- Completed the required first-three-unit consistency audit with independent prose, notebook/math, and asset reviews. Standardized dense-layer weight/bias conventions, optimizer-step order, artifact navigation, runtime labeling, and selective desi-hook use while preserving intentional prerequisite recaps.
- Added navigation-only Markdown cells to the Week 01 and Week 02 notebooks; their 14 executed code cells, saved outputs, and zero-error execution evidence remain unchanged.
- Rebuilt Week 03 into sourced Unicode-to-position notes, a 20-question interview guide, a deterministic 17-code-cell lab, a visual manifest, six original accessible SVGs, and two checksum-verified Creative Commons reference visuals.
- Clean-executed the Week 03 notebook repeatedly in the existing shared environment: all 72 executable assertions pass, three plots are retained, zero errors remain, and the deterministic tensor signature is `139.80972842`.
- Reconciled and retired `Transformers_Text_to_Attention.md` and `from_text_to_attention.ipynb`; their corrected useful value is now canonical and their originals remain recoverable from Git history and the safety tag.
- Retained `Transformers_Self_Attention_Part2.md` unchanged for the Week 04–05 reconciliation because Week 03 deliberately stops before attention mechanics.
- Rebuilt Week 04 into sourced self-attention notes, a 22-question interview guide, a deterministic 16-code-cell lab, a visual manifest, and seven original accessible SVGs.
- Clean-executed Week 04 in the existing shared environment: all 16 final checks pass, two plots are retained, zero errors remain, and the deterministic tensor signature is `29.0732881936`.
- Verified exact-weight PyTorch parity: functional SDPA and `nn.MultiheadAttention` outputs differ from the reference by at most `2.220e-16`; per-head weights differ by at most `1.110e-16`.
- Reconciled the donor's useful Week 04 Q/K/V and multi-head material in corrected form while retaining the root file for its Week 05 generation/KV-cache ownership.

## Known failures and limitations discovered

- The repository has no standalone dependency manifest, but the user-provided shared `F:\CODES\AI_Complete\ai-env` environment is available and verified; do not create another virtual environment.
- The Week 06 and Week 07 notebooks still lack their own completion-grade clean-run evidence; Weeks 01–04 now have acceptable execution records. Week 05's end-to-end bundle also remains QA pending.
- The retained root self-attention donor's Week 04 material is reconciled, but its generation/KV-cache sections and known cache inaccuracies still require the Week 05 pass.
- Twenty arXiv URL checks were inconclusive because of local TLS certificate verification, and one DataInterview check was rate-limited.
- The meaning of “DSA” and the scope of “advanced topics” remain unresolved.

## Exact next actions

1. Wait for the user to say “continue”; do not start Week 05 automatically.
2. On continuation, fully re-read `MASTER_PLAN.md`, `STYLE_GUIDE.md`, `COVERAGE_MATRIX.md`, and this file.
3. Re-audit the Week 05 notes, interview guide, any notebook ownership, and the generation/KV-cache sections of the retained root donor; update Week 05 coverage decisions and README before teaching edits.
4. Rebuild and QA Week 05 only; preserve the boundary into Week 06 modern Transformer upgrades.

## Stop condition

Work must stop after Week 07 `Training first model`. Later syllabus rows remain in the audit but no notes, notebooks, visuals, interview guides, projects, or empty module folders may be auto-created for them.

**Current checkpoint:** Week 04 is complete and ready for its committed checkpoint. Resume at the Week 05 re-audit, not at content implementation.

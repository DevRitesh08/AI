# Curriculum Rebuild Progress

## Current checkpoint

| Field | State |
|---|---|
| Active phase | Phase 3/4 — sequential canonicalization and notebook QA |
| Phase status | Approved and in progress |
| Active teaching module | Orientation — AI History and Foundations |
| Working branch | `codex/curriculum-audit` |
| Audited base commit | `7b3269f` |
| Original content modified in Phase 1 | No |
| Approved build boundary | Orientation through Week 07 `Training first model`; later topics are audit-only backlog |
| Next authorized action | Re-audit and repair the Orientation pair, verify historical claims and visuals, then run its completion gate |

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
| Active teaching units, including orientation | 2 | 8 | 25% |
| Later syllabus modules/projects authorized for authoring | 0 | 0 | Not in scope |

Weeks 01 and 02 are complete. Existing material in the remaining units remains “QA pending” until its own canonical/source/visual/runtime gates pass.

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
- Moved canonical candidates with Git history. Cross-module Transformer donors remain untouched at the root; the neural legacy bundle was retired only after Week 02 reconciliation.
- Repaired relative links affected by notebook renames and the Week 05 → Week 06 cross-link.
- Rebuilt Week 01 notes around the tensor contract, storage semantics, shape operations, broadcasting, dtype/device rules, autograd, module state, and reproducibility.
- Expanded Week 01 to 18 answered interview questions with technical and layman's explanations.
- Rebuilt and clean-executed the Week 01 lab in the existing shared `F:\CODES\AI_Complete\ai-env` environment; all 14 code cells and the final verification passed.
- Localized and checksum-verified the CC BY 4.0 backpropagation SVG and documented every Week 01 visual.
- Rebuilt Week 02 notes, 24-question interview guide, and lab around affine layers, nonlinear capacity, XOR, stable loss contracts, shape-aware backpropagation, initialization, optimization, generalization, and fair debugging experiments.
- Clean-executed Week 02 in the existing shared environment: 14/14 code cells, 12/12 final checks, 100% NumPy/PyTorch XOR accuracy, and exact logits/loss parity.
- Added and visually rendered six original accessible Week 02 SVGs.
- Retired the reconciled misspelled neural note and six untrusted root PNGs; they remain recoverable from the safety tag.

## Known failures and limitations discovered

- `from_text_to_attention.ipynb` contains three Python syntax errors and a saved `NameError`; it is not runnable as delivered.
- The repository has no standalone dependency manifest, but the user-provided shared `F:\CODES\AI_Complete\ai-env` environment is available and verified; do not create another virtual environment.
- Three active-scope notebooks plus the broken root donor still lack clean-run evidence; Weeks 01 and 02 now have acceptable execution records.
- Twenty arXiv URL checks were inconclusive because of local TLS certificate verification, and one DataInterview check was rate-limited.
- The meaning of “DSA” and the scope of “advanced topics” remain unresolved.

## Exact next actions

1. Commit the completed Week 02 content, visual, runtime, and legacy-reconciliation evidence.
2. Re-read the required control files and re-audit Orientation before editing.
3. Correct chronology, distinguish symbolic/statistical/neural branches, and source historical claims conservatively.
4. Strengthen Orientation interview preparation and visuals without expanding later modules early.
5. Run the Orientation link/source/content gate, then perform the required three-unit cross-week consistency audit.

## Stop condition

Work must stop after Week 07 `Training first model`. Later syllabus rows remain in the audit but no notes, notebooks, visuals, interview guides, projects, or empty module folders may be auto-created for them.

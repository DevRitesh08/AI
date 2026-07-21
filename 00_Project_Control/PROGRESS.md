# Curriculum Rebuild Progress

## Current checkpoint

| Field | State |
|---|---|
| Active phase | Phase 3/4 — sequential canonicalization and notebook QA |
| Phase status | Approved and in progress |
| Active teaching module | Week 02 — Neural Networks from Scratch |
| Working branch | `codex/curriculum-audit` |
| Audited base commit | `7b3269f` |
| Original content modified in Phase 1 | No |
| Approved build boundary | Orientation through Week 07 `Training first model`; later topics are audit-only backlog |
| Next authorized action | Reconcile and repair Week 02 prose, visuals, and notebook; then run its full QA gate |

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
| Active teaching units, including orientation | 1 | 8 | 12.5% |
| Later syllabus modules/projects authorized for authoring | 0 | 0 | Not in scope |

Week 01 is complete. Existing material in the remaining units remains “QA pending” until its own canonical/source/visual/runtime gates pass.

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
- Moved canonical candidates with Git history; unsafe legacy donors remain untouched at the root.
- Repaired relative links affected by notebook renames and the Week 05 → Week 06 cross-link.
- Rebuilt Week 01 notes around the tensor contract, storage semantics, shape operations, broadcasting, dtype/device rules, autograd, module state, and reproducibility.
- Expanded Week 01 to 18 answered interview questions with technical and layman's explanations.
- Rebuilt and clean-executed the Week 01 lab in the existing shared `F:\CODES\AI_Complete\ai-env` environment; all 14 code cells and the final verification passed.
- Localized and checksum-verified the CC BY 4.0 backpropagation SVG and documented every Week 01 visual.

## Known failures and limitations discovered

- `from_text_to_attention.ipynb` contains three Python syntax errors and a saved `NameError`; it is not runnable as delivered.
- `02-neural-networks-from-scratch/neural-networks-from-scratch-lab.ipynb` contains mathematical and backpropagation-order correctness issues.
- The repository has no standalone dependency manifest, but the user-provided shared `F:\CODES\AI_Complete\ai-env` environment is available and verified; do not create another virtual environment.
- Four remaining notebooks lack cell IDs and/or clean-run evidence; Week 01 now has acceptable clean execution evidence.
- One legacy Markdown image reference is malformed, and `image-4.png` is orphaned.
- Local PNGs lack adequate provenance/license metadata; several are misleading, blurry, or redundant.
- Twenty arXiv URL checks were inconclusive because of local TLS certificate verification, and one DataInterview check was rate-limited.
- The meaning of “DSA” and the scope of “advanced topics” remain unresolved.

## Exact next actions

1. Commit the completed Week 01 content, visual, runtime, and control evidence.
2. Re-audit Week 02 against the canonical and legacy neural-network material.
3. Correct the Week 02 backpropagation math, update order, XOR claims, loss pairing, and experiment design.
4. Replace untrusted legacy slide images with original semantic visuals while retaining the originals until reconciliation is proven complete.
5. Execute Week 02 with the existing shared environment and record its QA evidence.

## Stop condition

Work must stop after Week 07 `Training first model`. Later syllabus rows remain in the audit but no notes, notebooks, visuals, interview guides, projects, or empty module folders may be auto-created for them.

# Curriculum Rebuild Progress

## Current checkpoint

| Field | State |
|---|---|
| Active phase | Phase 2 — safe structural setup |
| Phase status | Approved and in progress |
| Active teaching module | Week 01 — Tensors and PyTorch Foundations |
| Working branch | `codex/curriculum-audit` |
| Audited base commit | `7b3269f` |
| Original content modified in Phase 1 | No |
| Approved build boundary | Orientation through Week 07 `Training first model`; later topics are audit-only backlog |
| Next authorized action | Create the active 00–07 structure and root navigation, then process Week 01 |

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
| Active teaching units, including orientation | 0 | 8 | 0% |
| Later syllabus modules/projects authorized for authoring | 0 | 0 | Not in scope |

Existing strong material is classified as “QA pending,” not complete, because notebooks have not been clean-executed and canonical/source/visual gates have not been passed.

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

## Known failures and limitations discovered

- `from_text_to_attention.ipynb` contains three Python syntax errors and a saved `NameError`; it is not runnable as delivered.
- `02-neural-networks-from-scratch/neural-networks-from-scratch-lab.ipynb` contains mathematical and backpropagation-order correctness issues.
- No reproducible Python environment or dependency manifest exists.
- The available Python 3.12.10 environment does not currently contain the main notebook packages required for execution.
- Five notebooks lack cell IDs; five contain no saved execution counts/outputs. No notebook has acceptable clean-run evidence.
- One legacy Markdown image reference is malformed, and `image-4.png` is orphaned.
- Local PNGs lack adequate provenance/license metadata; several are misleading, blurry, or redundant.
- Twenty arXiv URL checks were inconclusive because of local TLS certificate verification, and one DataInterview check was rate-limited.
- The meaning of “DSA” and the scope of “advanced topics” remain unresolved.

## Exact next actions

1. Validate the full structural migration, current paths, and local links.
2. Commit the Phase 2 structure as a dedicated checkpoint.
3. Re-read the required control files and update Week 01 coverage before writing.
4. Execute the exact Week 01 plan in `MASTER_PLAN.md`.
5. Update all control documents and create the meaningful Week 01 commit.
6. Issue the Week 01 checkpoint and proceed to Week 02 unless a decision is required.

## Stop condition

Work must stop after Week 07 `Training first model`. Later syllabus rows remain in the audit but no notes, notebooks, visuals, interview guides, projects, or empty module folders may be auto-created for them.

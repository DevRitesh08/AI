# Changelog

This file records repository-changing work performed by the curriculum rebuild. Read-only audit observations belong in `QA_REPORT.md`; future content changes should name exact files and validation performed.

## 2026-07-21 23:09:22 +05:30 — First-three-unit consistency checkpoint

### Changed

- Standardized the Week 01 training-loop diagram and recall line to clear gradients before forward, matching its code and Week 02.
- Added an explicit Week 02 bridge between from-scratch matrix/bias shapes and PyTorch `nn.Linear` storage shapes.
- Reframed the duplicated Week 02 evaluation question around dropout/batch-normalization state leakage and restoring training mode.
- Reduced mechanical interview analogies to eight selective desi hooks in each of Weeks 01 and 02.
- Added reciprocal navigation to Week 01/02 notes, interview guides, manifests, READMEs, and navigation-only notebook cells.
- Corrected Week 01 visual-manifest semantics, documented the unmodified external SVG's accessibility limitation, normalized runtime labels, and removed internal QA history from learner READMEs.
- Recorded the user-requested pause immediately before the Week 03 re-audit.

### Validation

- Parsed both notebooks as JSON; Week 01 has 30 cells/14 code cells and Week 02 has 25 cells/14 code cells, with unique IDs, sequential saved execution counts, and zero error outputs.
- Resolved every local Markdown/notebook link across the repository: zero broken targets.
- Reverified the localized licensed SVG SHA-1 as `b4a2bddfcbc307d8140f621cc4a8fbadd073040e`.
- `git diff --check` passed apart from informational Windows line-ending notices.

### Resume point

- On “continue,” re-read the four required control files, add the Week 03 re-audit table before content edits, and resume with `03-text-representations-to-attention`. No Week 03 teaching content was changed here.

## 2026-07-21 22:56:24 +05:30 — Orientation completion

### Added

- Added `00-orientation-ai-history/VISUAL_RESOURCES.md` with purpose, provenance, source basis, accessibility policy, and explicit no-separate-license status.
- Added four original accessible SVGs: AI paradigm map, multi-lane history/dependency timeline, training-versus-inference lifecycle, and the Orientation–Week 07 learning roadmap.

### Changed

- Rebuilt `ai-history-and-foundations-notes.md` into a sourced, non-teleological history and engineering foundation covering taxonomy, parallel traditions, rules versus learned parameters, training/inference/evaluation, model versus system, learning signals, generalization, leakage, metrics, baselines, lifecycle, reliability, and the exact Week 01–07 bridge.
- Rebuilt `ai-history-and-foundations-interview-qna.md` into 20 non-duplicate recurring foundation/workflow questions with short, technical, layman's, trap, and follow-up layers, 14 implementation checks, and seven selective desi hooks.
- Expanded the Orientation README with purpose, prerequisites, learning objectives, unit boundary, no-notebook rationale, completion checks, visual roadmap, deliverables, and reciprocal navigation.
- Updated the root roadmap and persistent coverage, source, progress, and QA records with Orientation evidence.

### Scope decisions

- Removed detailed RNN equations, attention derivations, Transformer-block mechanics, decoding controls, scaling-law discussion, preference post-training, agents, retrieval, and other post-Week-07 teaching from Orientation.
- Kept only the historical and dependency-level bridge needed to understand Weeks 03–07.
- Created no virtual environment and no Orientation notebook; the shared `F:\CODES\AI_Complete\ai-env` remains the only project environment.

### Validation

- Verified 20/20 question structures, 14 implementation checks, seven selective desi hooks, one notes H1, zero broken local links, and zero forbidden detailed later-topic terms.
- Parsed all four SVGs as XML and verified dimensions, viewBox, title, description, ARIA linkage, unique IDs, and absence of scripts or remote assets.
- Rendered and visually inspected all four SVGs at native size; corrected timeline-era ambiguity, lifecycle retraining logic, terminology, scope, and label clipping.
- Completed two independent read-only technical/editorial reviews and addressed every actionable finding.
- `git diff --check` passed apart from informational Windows line-ending notices.

## 2026-07-21 22:06:13 +05:30 — Week 02 neural networks completion

### Added

- Added `02-neural-networks-from-scratch/VISUAL_RESOURCES.md`.
- Added six original accessible SVGs: affine neuron, dense-layer shapes, XOR hidden space, backpropagation graph, training loop, and train/validation curves.

### Changed

- Rebuilt `neural-networks-from-scratch-notes.md` with shape-first derivations, a numeric rent example, explicit XOR construction, fused loss contracts, full backpropagation, stable NumPy code, debugging, generalization, and fair ablations.
- Rebuilt `neural-networks-from-scratch-interview-qna.md` into 24 non-duplicate questions with short, technical, layman's, and desi-recall answers.
- Rebuilt `neural-networks-from-scratch-lab.ipynb` into a deterministic, download-free, CPU-only notebook with pure NumPy functions, finite differences, exact PyTorch parity, gradient accumulation, correct inference modes, and controlled diagnostics.
- Updated the module/root READMEs and all persistent control records with Week 02 evidence.

### Retired after reconciliation

- Removed `nueral-networks-from-scratch.md` and `image.png`, `image-1.png`, `image-2.png`, `image-4.png`, `image-5.png`, `image-6.png` from the working tree.
- Verified their unique high-value content was retained or replaced and no remaining learner file referenced the images.
- Originals remain recoverable at safety tag `pre-curriculum-reorg-20260721`.

### Validation

- Clean-executed all 14 notebook code cells; zero errors and 12/12 final checks passed.
- Achieved 100% XOR accuracy in NumPy and PyTorch; gradient-check error `3.657e-11`; exact logits/loss parity; largest framework gradient difference `1.735e-18`.
- Verified 24/24 Q&As contain all four answer layers.
- Parsed and rendered all six SVGs; corrected the one layout overlap found.
- Executed the canonical NumPy snippet separately; checked all local links, learner-facing provenance language, notebook side effects, remaining legacy donors, and diff whitespace.

## 2026-07-21 21:49:31 +05:30 — Week 01 tensors and PyTorch completion

### Added

- Added `01-tensors-and-pytorch/VISUAL_RESOURCES.md` with placement, purpose, provenance, licensing, and checksum records.
- Added the unmodified CC BY 4.0 asset `01-tensors-and-pytorch/assets/backpropagation-layer-derivatives.svg`.
- Added `.gitignore` rules for virtual environments, caches, datasets, model checkpoints, and other generated artifacts.

### Changed

- Rebuilt `tensors-and-pytorch-notes.md` around the tensor contract, construction/storage semantics, shape operations, views, broadcasting, dtype/device rules, autograd/VJPs, `nn.Module` state, and reproducibility.
- Expanded and corrected `tensors-and-pytorch-interview-qna.md` to 18 answered, non-duplicate questions with technical and layman's explanations.
- Rebuilt `tensors-and-pytorch-lab.ipynb` into a 29-cell, 14-code-cell, download-free lab with semantic cell IDs, deliberate failure demonstrations, assertions, and useful retained outputs.
- Updated the root and Week 01 README files to use the existing shared `..\ai-env` environment and record the Week 01 pass.
- Updated the coverage, progress, source, QA, master-plan, and changelog controls with exact Week 01 evidence.

### Validation

- Clean-executed all 14 notebook code cells in `F:\CODES\AI_Complete\ai-env`; zero error outputs and final verification `PASS`.
- Verified notebook JSON, nbformat 4.5, unique cell IDs, and sequential execution counts.
- Verified the licensed SVG byte size and SHA-1 against Wikimedia Commons metadata.
- Verified 18 question headings match 18 layman's-answer blocks; final repository-local link and staged-diff checks recorded at commit time.

### Environment correction

- Reused the user's existing PyTorch environment at `F:\CODES\AI_Complete\ai-env` and removed the accidental temporary `AI_Basics\.venv`; no new environment remains.

## 2026-07-21 21:20:21 +05:30 — Approved bounded structural migration

### Added

- Added the root `README.md` with prerequisites, active Orientation–Week 07 roadmap, environment status, project-control navigation, and the hard stopping boundary.
- Added a focused `README.md` to each active module from `00-orientation-ai-history/` through `07-training-first-model/`.
- Created annotated Git safety tag `pre-curriculum-reorg-20260721` at audited base commit `7b3269f` before moving files.

### Moved and renamed

- `AI_Fundamentals*` → `00-orientation-ai-history/ai-history-and-foundations-*`.
- `Intro. to Tensors/*` → `01-tensors-and-pytorch/tensors-and-pytorch-*`.
- Canonical neural pair and notebook → `02-neural-networks-from-scratch/`.
- `self_attention_from_scratch.ipynb` → `04-self-attention-from-scratch/self-attention-from-scratch-lab.ipynb`.
- `HTML/transformers-end-to-end-*` → `05-transformers-end-to-end/`.
- `what changed since 2017/*` → `06-modern-transformer-upgrades/`, with the notebook normalized to `*-lab.ipynb`.
- `Training first model/*` → `07-training-first-model/`, with the notebook normalized to `*-lab.ipynb`.

### Deliberately held unchanged

- Kept the misspelled legacy neural note, six root PNGs, two older Transformer notes, and the broken text-to-attention notebook at their original root paths.
- Did not create folders or content beyond Week 07.
- Did not create optional RNN/CNN material or later projects.

### Link and control updates

- Repaired notebook links affected by canonical notebook renames.
- Repaired the Week 05 end-to-end notes link to Week 06 modern upgrades.
- Updated master plan, inventory, coverage, progress, and QA records to distinguish original and current paths.

### Validation

- Verified the Git safety tag before migration.
- Verified all active module directories contain real files and that no later module directory exists.
- Verified every syntactically valid relative Markdown link resolves.
- Verified all ten migration-hold files are unchanged from base commit `7b3269f`.
- Removed only seven verified-empty migration directories; pre-existing empty directories were left untouched.

## 2026-07-21 20:40:30 +05:30 — Phase 1 control layer

### Added

- Created Git branch `codex/curriculum-audit` from audited base commit `7b3269f`.

| File changed | Change type | Reason | Validation performed |
|---|---|---|---|
| `00_Project_Control/MASTER_PLAN.md` | Added | Persist objective, proposed structure, execution stages, risks, and completion rules | Checked structure against all syllabus items and preserved approval gate. |
| `00_Project_Control/INVENTORY.md` | Added | Record every original file, empty directory, duplicate cluster, quality state, and proposed disposition | Reconciled 34 original non-Git files with recursive filesystem scan; separately listed eight generated control files. |
| `00_Project_Control/COVERAGE_MATRIX.md` | Added | Map existing and missing material to orientation, Modules 01–20, and Projects 01–04 | Checked every numbered syllabus line and project; used conservative 0-complete status. |
| `00_Project_Control/PROGRESS.md` | Added | Persist checklist-based status, failures, pending work, and next task | Reconciled 9/9 audit checklist items and 0/21 module completion with QA state. |
| `00_Project_Control/CHANGELOG.md` | Added | Create an auditable repository-change ledger | Checked required date, path, change type, reason, and validation fields. |
| `00_Project_Control/SOURCES.md` | Added | Record curriculum inputs, supplied resources, existing-source audit, and source policy | Checked required source metadata fields and separated verified, unverified, and not-yet-evaluated states. |
| `00_Project_Control/STYLE_GUIDE.md` | Added | Standardize notes, code, notebooks, visuals, navigation, interview Q&A, and desi intuition | Compared against the strongest current Transformer/tensor/training interview-note patterns. |
| `00_Project_Control/QA_REPORT.md` | Added | Persist content, notebook, link, visual, duplication, and coverage failures | Cross-checked prose, notebook, asset, link, and syllabus audit findings. |

### Audited without modifying source material

- Recursively classified 34 non-Git files and two empty directories.
- Read all 15 Markdown files and statically inspected all six notebooks.
- Reviewed six local PNGs and existing remote visual references.
- Checked valid relative links and sampled/reached external sources programmatically.
- Compared current coverage with the supplied syllabus image.
- Identified canonical candidates, overlap clusters, technical contradictions, code failures, and missing modules.

### Explicitly not changed

- No existing Markdown note or interview guide was edited.
- No notebook was edited or executed.
- No image was edited or deleted.
- No original file or directory was renamed or moved.
- No legacy artifact was archived.
- No mass curriculum folder structure was created.
- No dependency was installed.

### Validation

- Confirmed the work took place on `codex/curriculum-audit`.
- Control documents were checked for required filenames, internal status consistency, and the Phase 1 approval boundary.

## Entry template for future phases

```text
## YYYY-MM-DD HH:MM:SS +05:30 — concise checkpoint name

### Added
- ...

### Changed
- path — what changed and why

### Moved/renamed
- old path → new path

### Archived
- path — safety reference and unique-content disposition

### Validation
- commands/checks and outcomes

### Open issues
- severity, owner/checkpoint, and next action
```

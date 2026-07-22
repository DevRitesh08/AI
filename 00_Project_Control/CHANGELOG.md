# Changelog

This file records repository-changing work performed by the curriculum rebuild. Read-only audit observations belong in `QA_REPORT.md`; future content changes should name exact files and validation performed.

## 2026-07-22 23:33:30 +05:30 — Week 05 Transformers end-to-end completion

### Added

- Added `VISUAL_RESOURCES.md` and eight original accessible SVGs covering the Week boundary, end-to-end language-model flow, vanilla block anatomy, architecture families, mask taxonomy, training versus decoding, layer-wise KV caching, and memory/latency accounting.

### Changed

- Rebuilt `transformers-end-to-end-notes.md` into a 4,146-word vanilla-system guide covering residuals, LayerNorm, pre/post-norm, FFNs, dropout, the block-to-logit path, weight tying, architecture families, masks, generation, exact cache reasoning, decoding controls, accounting, and debugging.
- Rebuilt `transformers-end-to-end-interview-qna.md` from 28 overlapping questions into 24 Week-05-owned AI-engineering questions. Every question has short, build, layman's, and trap/follow-up layers; eight use selective desi recall hooks.
- Replaced the remote architecture image and Mermaid-heavy presentation with offline local visuals; popular visual notes remain optional links rather than copied assets.
- Updated root/module navigation and master, coverage, progress, inventory, sources, QA, and changelog controls to the completed Week 05 checkpoint.

### Donor disposition

- Reconciled the remaining useful generation, autoregressive-loop, cache, TTFT/TPOT, memory, and revision value from `Transformers_Self_Attention_Part2.md`.
- Corrected its token-ID-based cache explanation, double-counted cache formula, word/token conflation, absolute latency claims, and unsupported proprietary model dimensions.
- Retired the donor after reconciliation; it remains recoverable from Git history and safety tag `pre-curriculum-reorg-20260721`.

### Validation

- Verified one H1 per learner-facing Markdown file, 24/24 complete interview-answer schemas, eight desi hooks, 4,146 notes words, 3,580 guide words, and zero broken Week 05 local links.
- Recalculated attention/FFN/tied-model parameter examples and the `805,306,368`-byte (`768 MiB`) cache example.
- Reached and checked the primary/official sources for the Transformer, LayerNorm/pre-LN, BERT, GPT-style generative pretraining, T5, caching, generation, and TTFT/TPOT definitions.
- Parsed all eight SVGs as XML, verified `1200×700` dimensions and accessibility metadata, rendered them at native size with installed headless Chrome, visually inspected them, corrected clipping/collisions, and re-rendered.
- Scope scan confirms modern upgrades appear only as Week 06 handoffs and no Week 07 training loop was implemented. No new environment or package was created.

### Resume point

- Pause after the committed Week 05 checkpoint. On “continue,” begin with the Week 06 re-audit and control-file reread; do not start Week 07.

## 2026-07-22 22:17:56 +05:30 — Week 04 self-attention completion

### Added

- Added `self-attention-from-scratch-notes.md`, covering the exact `[B,T,D]` input contract through Q/K/V, directed compatibility, scaling, masks, safe softmax, value mixing, multi-head shapes, `W_O`, complexity, PyTorch contracts, and debugging.
- Added `self-attention-from-scratch-interview-qna.md` with 22 nonduplicate AI-engineering questions, complete short/build/layman layers, six selective desi hooks, and 14 rapid implementation checks.
- Added `VISUAL_RESOURCES.md` and seven original accessible SVGs for the week boundary, Q/K/V roles, attention shape flow, scaling/saturation, mask timing, combined masks, and multi-head split/merge.

### Changed

- Rebuilt `self-attention-from-scratch-lab.ipynb` from an unbatched NumPy toy into a 26-cell/16-code-cell deterministic PyTorch lab with batch masks, failure demonstrations, fully masked rows, SDPA/MHA parity, dropout behavior, complexity measurements, IDs, saved outputs, and two plots.
- Replaced unsupported model dimensions and misleading claims about semantic guarantees, probabilities, scaling, and head roles with sourced, testable statements.
- Converted the Week 04 README from an active audit plan into the learner-facing canonical artifact/runtime/completion guide.
- Updated root navigation and master, coverage, progress, inventory, source, QA, and changelog controls to the completed Week 04 checkpoint.

### Donor disposition

- Reconciled the Q/K/V, scaled-attention, value-mixing, and multi-head value from `Transformers_Self_Attention_Part2.md` into corrected Week 04 artifacts.
- Retained the donor unchanged at the repository root because its generation and KV-cache material belongs to Week 05. It remains protected by Git history and safety tag `pre-curriculum-reorg-20260721`.

### Validation

- Clean-executed all 16 code cells in `F:\CODES\AI_Complete\ai-env`; counts are sequential, outputs contain zero errors, 16/16 final checks pass, and deterministic signature is `29.0732881936`.
- Verified manual score/value calculations; scaling variances; mask-before-softmax failure modes; all-masked-row policy; no future/padding-key leakage; split/merge round trip; and explicit padded-query cleanup.
- Exact-weight maximum differences: functional SDPA output `2.220e-16`; `nn.MultiheadAttention` output `2.220e-16`; per-head weights `1.110e-16`.
- Parsed and native-size rendered all seven SVGs, then corrected oversized markers, unintended path fills, and a text overlap found during visual inspection. Both notebook plots were extracted and inspected.
- Verified one H1 per notes/guide, 22/22 answer structures, unique notebook IDs, no code-side installs/downloads/file writes, and zero broken repository-local links.

### Resume point

- Pause after the committed Week 04 checkpoint. On “continue,” begin with the Week 05 re-audit and control-file reread; do not start Week 06 or later content.

## 2026-07-22 21:35:10 +05:30 — Week 03 text representations completion

### Added

- Added `text-representations-to-attention-notes.md`, covering raw Unicode through position-aware `[B,T,D]` with sparse baselines, tokenizer contracts, deterministic BPE, multilingual measurements, embeddings, geometry caveats, and the precise remaining context gap.
- Added `text-representations-to-attention-interview-qna.md` with 20 nonduplicate AI-engineering questions; every question has short, technical, and layman's answer layers.
- Added a 32-cell/17-code-cell deterministic lab with from-scratch TF–IDF and mini-BPE, PyTorch embedding checks, controlled row updates, PPMI/SVD geometry, robust sinusoidal positions, and an explicit Week 04 handoff.
- Added `VISUAL_RESOURCES.md`, six original accessible SVGs, two unmodified Creative Commons reference visuals, and three retained notebook plots.

### Changed

- Rebuilt the Week 03 README from a plan into a learner-facing module guide with linked artifacts, runtime evidence, scope boundary, donor disposition, and completion status.
- Added 25 registered Week 03 sources spanning standards, official documentation, primary research, interview methodology, licensed visuals, and selected supplementary intuition.
- Updated the root roadmap and master, coverage, progress, inventory, QA, source, and changelog controls from Week 03 planned to complete.
- Corrected the Orientation roadmap handoff so Week 03 supplies order while exposing why context is still missing; Week 04 owns contextual mixing.
- Tightened Unicode/pipeline wording, BPE tie behavior, sparse-versus-dense visual semantics, gradient conditions, multilingual comparison methodology, contextual-state scope, sinusoidal odd-width behavior, and external visual attribution during review.

### Retired after reconciliation

- Removed `Transformers_Text_to_Attention.md` and `from_text_to_attention.ipynb` after retaining or replacing every useful Week 03 concept in corrected canonical form.
- Excluded the donors' syntax errors, saved `NameError`, installs/downloads, unsafe allocations, GloVe/Word2Vec conflation, reversed frequency narration, unsupported proprietary details, and categorical claims.
- Retained `Transformers_Self_Attention_Part2.md` unchanged because its unique material belongs to Weeks 04–05. Retired files remain recoverable from Git history and tag `pre-curriculum-reorg-20260721`.

### Validation

- Clean-executed all 17 code cells in `F:\CODES\AI_Complete\ai-env`; all 72 executable assertions pass, execution counts are sequential, three plots are retained, zero errors remain, and the final signature is `139.80972842`.
- Repeated clean execution produced the same signature; the final saved post-layout run completed in 12.543 seconds with `FINAL CHECK: PASS`.
- Parsed and native-size rendered all six original SVGs; verified accessibility metadata, dimensions, visual layout, and corrected every review finding.
- Reverified external visual sizes and SHA-1 hashes: word embedding `7d1280536ab089c6921424a1f6734af4e4179dd4`; absolute position `3140c1484847687ee6419474ad1f14fba4a9210c`.
- Completed independent Q&A and asset/control reviews plus full primary-agent notes/code/visual review; checked local links, notebook boundaries, source records, and diff whitespace.

### Resume point

- Pause after the committed Week 03 checkpoint. On “continue,” begin with the Week 04 re-audit and control-file reread; do not start Week 05 or later content.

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

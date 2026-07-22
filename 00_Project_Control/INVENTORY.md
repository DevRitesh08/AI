# Repository Inventory

## Audit scope and method

This inventory covers the repository recursively as observed on 2026-07-21. Git internals are excluded from the content count. Files were classified by format, teaching role, likely syllabus destination, quality, duplication risk, and proposed handling. Proposed actions are not yet executed.

## Summary

| Category | Count | Approximate size | Observation |
|---|---:|---:|---|
| Markdown | 15 | 403,488 bytes | Main source of teaching content; quality ranges from strong canonical candidates to error-prone legacy notes. |
| Jupyter notebooks | 6 | 136,736 bytes | None has verified clean execution evidence in the audited environment. |
| PNG images | 6 | 3,171,435 bytes | All unique, generically named, and missing local provenance/license metadata. |
| IDE metadata | 7 | not instructional | Six shared files are tracked; `workspace.xml` is ignored. |
| **Original non-Git files audited** | **34** | — | No Python scripts, datasets, PDFs, Office documents, HTML files, audio/video, environment manifests, or requirements files were found. |

The eight control documents created after the read-only scan bring the current non-Git file count to 42. They are listed separately below so the original audit baseline remains explicit.

## File-by-file inventory

Quality labels describe the present artifact, not the importance of its topic. “Archive” always means only after safety snapshot, unique-content extraction, and approval.

| # | Original path at Phase 1 audit | Type / role | Likely destination | Present quality | Duplication / risk | Proposed action after approval |
|---:|---|---|---|---|---|---|
| 1 | `AI_Fundamentals.md` | Notes | `00-orientation-ai-history` | Medium–high | Section order is broken; some broad historical claims need nuance; repetitive structure; little house-style intuition | Keep as canonical base; edit, source, add navigation, and apply house style. |
| 2 | `AI_Fundamentals-interview-qna.md` | Interview guide | `00-orientation-ai-history` | High | No reciprocal navigation; answer pattern is less consistent than newer guides | Keep; align with interview template and add targeted follow-ups. |
| 3 | `nueral-networks-from-scratch.md` | Legacy notes; misspelled path | `01-neural-networks-and-pytorch` | Low | Heavy overlap; malformed image markup; unsupported or incorrect claims; provenance language | Diff for unique value, correct anything retained, then archive the superseded file. |
| 4 | `neural-networks-from-scratch-notes.md` | Notes | `01-neural-networks-and-pytorch` | High | No reciprocal interview link; few visuals/desi hooks; some mechanical headings | Keep as canonical neural-note base and enrich selectively. |
| 5 | `neural-networks-from-scratch-interview-qna.md` | Interview guide | `01-neural-networks-and-pytorch` | High | Needs companion links, desi hooks, and more follow-up/debugging prompts | Keep and standardize. |
| 6 | `neural_networks_from_scratch.ipynb` | Lab notebook | `01-neural-networks-and-pytorch` | Medium; critical fixes required | Wrong MSE derivative, stale-weight backprop bug, incorrect XOR/loss claims, uncontrolled comparison, global-state risk | Correct and rebuild as canonical lab; clean-execute before completion. |
| 7 | `from_text_to_attention.ipynb` | Legacy/unfinished notebook | `04-attention-from-scratch` | Low; currently broken | Three syntax errors, saved `NameError`, out-of-order execution, large unsafe allocations, stops before attention | Rebuild or merge only after content diff; do not treat as runnable. |
| 8 | `self_attention_from_scratch.ipynb` | Lab notebook | `04-attention-from-scratch` | Medium–high base | Missing batch and masks; lacks PyTorch parity/residual context; unsupported model claims; no execution proof | Keep as canonical simple-attention lab and extend. |
| 9 | `Transformers_Text_to_Attention.md` | Older Transformer notes | `04-attention-from-scratch` / `05-modern-attention-and-llm-training` | Low–medium | Mostly superseded; several categorical or technically unreliable tokenization/position claims | Extract corrected unique explanations, then archive. |
| 10 | `Transformers_Self_Attention_Part2.md` | Older Transformer notes | `04-attention-from-scratch` / `05-modern-attention-and-llm-training` | Low–medium | Mostly superseded; invalid probability example, decoder leakage, KV-cache formula issue, unsupported GPT-4 details | Extract corrected unique value, then archive. |
| 11 | `HTML/transformers-end-to-end-notes.md` | Canonical-candidate notes (Markdown in misleading folder) | `05-modern-attention-and-llm-training` | High | Missing MLA/DSA and notebook links; char/byte distinction too loose; GQA discussion does not match MHA-only code skeleton | Keep as canonical Transformer base; repair and relocate after approval. |
| 12 | `HTML/transformers-end-to-end-interview-qna.md` | Canonical-candidate interview guide | `05-modern-attention-and-llm-training` | High | One complexity analogy incorrectly attributes quadratic scaling to batch size; misleading folder | Keep, correct, add navigation, and relocate after approval. |
| 13 | `Intro. to Tensors/tensor-and-pytorch-foundations-notes.md` | Notes | `01-neural-networks-and-pytorch` | High | Math-delimiter issues, remote visual, little desi intuition, no interview backlink | Keep as tensor prerequisite; repair and cross-link. |
| 14 | `Intro. to Tensors/tensor-and-pytorch-foundations-interview-qna.md` | Interview guide | `01-neural-networks-and-pytorch` | High; house-style reference | Needs navigation/source verification | Keep and use as one style baseline. |
| 15 | `Intro. to Tensors/tensor-and-pytorch-foundations.ipynb` | Lab notebook | `01-neural-networks-and-pytorch` | High static base | Missing `view`/`reshape`, dtype/device, detach/inference examples, assertions, outputs, cell IDs | Keep, extend, and clean-execute. |
| 16 | `what changed since 2017/modern-transformer-upgrades-notes.md` | Advanced notes | `05-modern-attention-and-llm-training` | High | Math/backlink cleanup; source checks; gaps for MLA/DSA and concrete cache implementation | Keep as complementary deep dive, not a duplicate of end-to-end notes. |
| 17 | `what changed since 2017/modern-transformer-upgrades-interview-qna.md` | Interview guide | `05-modern-attention-and-llm-training` | High; house-style reference | Needs reciprocal navigation and final source/claim QA | Keep and standardize. |
| 18 | `what changed since 2017/modern-transformer-upgrades.ipynb` | Component lab | `05-modern-attention-and-llm-training` | High static base | Missing MHA/MQA/GQA comparison, actual cache, MLA/DSA, SDPA, norm comparison; device/repeat risks | Keep as canonical modern-components lab and extend. |
| 19 | `Training first model/small-modern-llm-training-notes.md` | Applied notes | `05-modern-attention-and-llm-training` | High | Math cleanup; needs stronger production/runtime safety guidance | Keep as applied training companion and cross-link. |
| 20 | `Training first model/small-modern-llm-training-interview-qna.md` | Interview guide | `05-modern-attention-and-llm-training` | High; house-style reference | Needs reciprocal navigation and final source/claim QA | Keep and standardize. |
| 21 | `Training first model/small-modern-llm-training.ipynb` | Training lab | `05-modern-attention-and-llm-training` | Medium–high base | Unsafe default workload, network/data/checkpoint side effects, train/eval RNG and mode issues, global device, repeated component code | Keep, refactor to safe profiles, make reproducible, then clean-execute. |
| 22 | `image.png` | Local PNG: dense network + neuron | `01-neural-networks-and-pytorch/assets` | Readable | Generic name; no provenance/license; overlaps other neuron visuals | Recreate an original semantic diagram or document provenance before use. |
| 23 | `image-1.png` | Local PNG: forward/backward/loss/optimizer | `01-neural-networks-and-pytorch/assets` | Medium | Busy and potentially misleading route; no provenance; overlaps `image-6.png` | Recreate clearer original training-loop diagram; then retire legacy asset. |
| 24 | `image-2.png` | Local PNG: neuron | `01-neural-networks-and-pytorch/assets` | Low | Activation shown with an integral-like symbol and bias omitted; no provenance | Replace with technically correct original visual. |
| 25 | `image-4.png` | Local PNG: linear-layer collapse slide crop | `01-neural-networks-and-pytorch/assets` | Low–medium | Orphaned; blurry partial slide with cursor; likely target of malformed link; no provenance | Recover concept in an original diagram, then retire crop. |
| 26 | `image-5.png` | Local PNG: neuron with bias | `01-neural-networks-and-pytorch/assets` | Medium | Better formula but cluttered/generative artifacts; no provenance; overlaps `image-2.png` | Recreate a clean canonical neuron diagram. |
| 27 | `image-6.png` | Local PNG: backpropagation | `01-neural-networks-and-pytorch/assets` | Medium | Compact but oversimplified; no provenance; overlaps `image-1.png` | Recreate a precise computational-graph visual. |
| 28 | `.idea/.gitignore` | IDE metadata | None | Not instructional | Repository tooling only | Keep outside curriculum navigation; review later with repository hygiene policy. |
| 29 | `.idea/AI.iml` | IDE module metadata | None | Not instructional | Repository tooling only | Keep outside curriculum navigation; do not edit during content work. |
| 30 | `.idea/inspectionProfiles/profiles_settings.xml` | IDE inspection metadata | None | Not instructional | Repository tooling only | Keep outside curriculum navigation; review later with repository hygiene policy. |
| 31 | `.idea/misc.xml` | IDE metadata | None | Not instructional | Repository tooling only | Keep outside curriculum navigation; review later with repository hygiene policy. |
| 32 | `.idea/modules.xml` | IDE metadata | None | Not instructional | Repository tooling only | Keep outside curriculum navigation; review later with repository hygiene policy. |
| 33 | `.idea/vcs.xml` | IDE VCS metadata | None | Not instructional | Repository tooling only | Keep outside curriculum navigation; review later with repository hygiene policy. |
| 34 | `.idea/workspace.xml` | User-specific IDE workspace metadata; ignored | None | Not instructional | Local state, not tracked | Leave untouched; exclude from teaching and release QA. |

## Empty directories

| Path | Observation | Proposed action |
|---|---|---|
| `.agents/` | Empty | Leave untouched unless later tooling explicitly needs it. |
| `docs/` | Empty | Decide after structure approval whether it has a distinct publishing role; do not populate by default. |

## Duplication map

| Cluster | Relationship | Safe resolution rule |
|---|---|---|
| Neural-network prose | The misspelled `nueral-networks-from-scratch.md` legacy note substantially overlaps the canonical pair | Preserve originals; extract only unique, correct material; never merge unsupported claims. |
| Transformer prose | Two older root notes substantially overlap the end-to-end pair | Use the end-to-end pair as base; reconcile line by line and archive only after QA. |
| Transformer component/training material | End-to-end, modern-upgrades, and small-training pairs share foundations | Keep distinct purposes: conceptual spine, optimized components, and applied training; cross-link instead of flattening. |
| Neuron visuals | `image.png`, `image-2.png`, and `image-5.png` | Replace with one or two original diagrams serving distinct learning questions. |
| Training/backprop visuals | `image-1.png` and `image-6.png` | Replace with a precise training-loop visual plus a computational graph if both are pedagogically needed. |
| Notebook component code | Modern-upgrades and small-training notebooks repeat several definitions | Extract shared educational logic only if doing so does not make notebooks harder to run independently. |

## Historical repository observation

Git history contains a previously deleted `.idea/image-3.png`. It is not referenced by current teaching content. Its existence should be considered during the pre-reorganization safety snapshot, but it should not be restored without a demonstrated instructional need.

## Phase 2 migration record

The original-path table above remains the immutable audit baseline. Current paths after the approved structural migration are:

| Original path/group | Current path | State |
|---|---|---|
| `AI_Fundamentals.md` | `00-orientation-ai-history/ai-history-and-foundations-notes.md` | Moved and renamed with Git history. |
| `AI_Fundamentals-interview-qna.md` | `00-orientation-ai-history/ai-history-and-foundations-interview-qna.md` | Moved and renamed with Git history. |
| `Intro. to Tensors/*-notes.md` | `01-tensors-and-pytorch/tensors-and-pytorch-notes.md` | Moved and link-normalized. |
| `Intro. to Tensors/*-interview-qna.md` | `01-tensors-and-pytorch/tensors-and-pytorch-interview-qna.md` | Moved and link-normalized. |
| `Intro. to Tensors/*.ipynb` | `01-tensors-and-pytorch/tensors-and-pytorch-lab.ipynb` | Moved; execution QA pending. |
| Canonical root neural notes | `02-neural-networks-from-scratch/neural-networks-from-scratch-notes.md` | Moved and link-normalized. |
| Canonical root neural interview guide | `02-neural-networks-from-scratch/neural-networks-from-scratch-interview-qna.md` | Moved. |
| `neural_networks_from_scratch.ipynb` | `02-neural-networks-from-scratch/neural-networks-from-scratch-lab.ipynb` | Moved; critical corrections pending. |
| `self_attention_from_scratch.ipynb` | `04-self-attention-from-scratch/self-attention-from-scratch-lab.ipynb` | Rebuilt and clean-executed in Week 04. |
| `HTML/transformers-end-to-end-*` | `05-transformers-end-to-end/transformers-end-to-end-*` | Moved from misleading folder; cross-link repaired. |
| `what changed since 2017/*` | `06-modern-transformer-upgrades/` | Three canonical files moved; notebook links repaired. |
| `Training first model/*` | `07-training-first-model/` | Three canonical files moved; notebook links repaired. |
| Root legacy neural note and six PNGs | Retired from the working tree after Week 02 reconciliation | Useful motivation, numeric example, implementation flow, interview practice, and resources were incorporated in canonical Week 02 artifacts; misleading/unsupported material was excluded. Originals remain recoverable from tag `pre-curriculum-reorg-20260721`. |
| `Transformers_Text_to_Attention.md`, `from_text_to_attention.ipynb` | Retired from the working tree after Week 03 reconciliation | Useful text-unit, BPE, embedding, geometry, and position material was retained in corrected canonical form; unsafe code and inaccurate claims were excluded. Originals remain recoverable from the safety tag. |
| `Transformers_Self_Attention_Part2.md` | Retired after Week 05 reconciliation | Corrected attention value lives in Week 04; corrected generation/cache value lives in Week 05. Technical errors and unsupported model details were excluded; recovery remains available through Git history and the safety tag. |

The empty legacy source folders created by moving canonical files were removed after verifying they contained no files. Pre-existing empty `.agents/` and `docs/` directories were left untouched.

## Week 02 additions and retirements

| Current path or group | State | Validation |
|---|---|---|
| `02-neural-networks-from-scratch/VISUAL_RESOURCES.md` | Added canonical visual manifest | All listed relative links resolve. |
| `02-neural-networks-from-scratch/assets/*.svg` | Six original diagrams added | XML parse, accessibility metadata, `1200×700` view box, and rendered layout checks passed. |
| Canonical Week 02 notes/Q&A/lab | Rebuilt and complete | 24 Q&As with four answer layers; 14/14 clean-executed code cells; 12/12 final assertions. |
| Misspelled root neural note and six generic PNGs | Removed after reconciliation | Safety tag verified; no remaining learner-facing references; all high-value unique material retained or replaced. |

## Week 03 additions and retirements

| Current path or group | State | Validation |
|---|---|---|
| `03-text-representations-to-attention/text-representations-to-attention-notes.md` | Added canonical notes | Unicode through position-aware `[B,T,D]`; sourced and reviewed; stops before attention mechanics. |
| `03-text-representations-to-attention/text-representations-to-attention-interview-qna.md` | Added canonical interview guide | 20 nonduplicate questions; all short, technical, and layman layers present; six selective desi hooks. |
| `03-text-representations-to-attention/text-representations-to-attention-lab.ipynb` | Added canonical lab | 32 cells/17 code, 72 assertions, three retained plots, sequential saved counts, zero errors, deterministic signature `139.80972842`. |
| `03-text-representations-to-attention/VISUAL_RESOURCES.md` and `assets/` | Added canonical visual set | Six original accessible SVGs plus two unmodified, checksum-verified Creative Commons visuals; all local links resolve. |
| `Transformers_Text_to_Attention.md` and `from_text_to_attention.ipynb` | Removed after reconciliation | Unique high-value concepts retained or replaced; three syntax errors, saved `NameError`, installs/downloads, unsafe allocations, and incorrect claims excluded. |
| `Transformers_Self_Attention_Part2.md` | Retained at root | Deliberately deferred to the Week 04–05 reconciliation; unchanged in Week 03. |

## Week 04 additions and donor carry-forward

| Current path or group | State | Validation |
|---|---|---|
| `04-self-attention-from-scratch/self-attention-from-scratch-notes.md` | Added canonical notes | Q/K/V through `W_O`, including scaling, masks, empty rows, complexity, PyTorch contracts, and strict Week 05 boundary. |
| `04-self-attention-from-scratch/self-attention-from-scratch-interview-qna.md` | Added canonical interview guide | 22 nonduplicate questions; all short, build, and layman layers present; six selective desi hooks and 14 rapid-fire checks. |
| `04-self-attention-from-scratch/self-attention-from-scratch-lab.ipynb` | Rebuilt canonical lab | 26 cells/16 code, sequential saved counts, two plots, zero errors, 16 final passes, deterministic signature `29.0732881936`. |
| `04-self-attention-from-scratch/VISUAL_RESOURCES.md` and `assets/` | Added canonical visual set | Seven original accessible SVGs; XML/accessibility checks and native-size rendering/inspection passed. |
| `Transformers_Self_Attention_Part2.md` | Retained at root | Week 04 material reconciled and corrected; donor remains because its generation/KV-cache material is owned by Week 05. |

## Week 05 additions and donor retirement

| Current path or group | State | Validation |
|---|---|---|
| `05-transformers-end-to-end/transformers-end-to-end-notes.md` | Rebuilt canonical notes | 4,146 words; vanilla block through cached generation; exact formulas, boundaries, local links, and source checks pass. |
| `05-transformers-end-to-end/transformers-end-to-end-interview-qna.md` | Rebuilt canonical interview guide | 24 nonduplicate Week-05-owned questions; all short/build/layman/trap layers present; eight selective desi hooks. |
| `05-transformers-end-to-end/VISUAL_RESOURCES.md` and `assets/` | Added canonical visual set | Eight original accessible SVGs; XML/accessibility checks and native-size rendering/inspection pass. |
| Week 05 notebook | Deliberately not created | Weeks 04, 06, and 07 own the implementation progression; README records the no-ceremonial-notebook decision. |
| `Transformers_Self_Attention_Part2.md` | Removed after reconciliation | Corrected generation/cache concepts incorporated; wrong cache rationale/formula, absolute latency claims, and unsupported dimensions excluded; Git/tag recovery verified. |

## Phase 1 generated control files

| Current path | Role | Planned action |
|---|---|---|
| `00_Project_Control/MASTER_PLAN.md` | Objective, structure, phases, risks, completion gates | Maintain at every checkpoint. |
| `00_Project_Control/INVENTORY.md` | Persistent file and disposition inventory | Update after every approved create/move/archive action. |
| `00_Project_Control/COVERAGE_MATRIX.md` | Topic-to-syllabus coverage map | Re-read and update before each module. |
| `00_Project_Control/PROGRESS.md` | Checklist-based execution status | Update at every checkpoint. |
| `00_Project_Control/CHANGELOG.md` | Repository change ledger | Append exact changes and validation. |
| `00_Project_Control/SOURCES.md` | Source and visual-license register | Add verified sources during module research. |
| `00_Project_Control/STYLE_GUIDE.md` | Writing, code, notebook, visual, and interview conventions | Re-read before each module; revise only deliberately. |
| `00_Project_Control/QA_REPORT.md` | Findings, failures, and resolution state | Update after every QA run. |

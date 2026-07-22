# AI/ML Curriculum Rebuild — Master Plan

## Control status

- Repository root: `F:\CODES\AI_Complete\AI_Basics`
- Audit date: 2026-07-21 (Asia/Calcutta)
- Working branch: `codex/curriculum-audit`
- Audit base commit: `7b3269f`
- Current phase: **Phase 3/4 — sequential canonicalization and notebook QA**
- Current checkpoint: **Orientation and Weeks 01–05 complete; next authorized unit is the Week 06 re-audit**
- Approval recorded: 2026-07-21
- Approved build boundary: through `Training first model` only; later syllabus topics remain audit-only backlog.
- Safety state: Phase 1 originals are preserved by Git history and safety tag `pre-curriculum-reorg-20260721`; the active canonical copies are now being repaired one week at a time.

## Interpreting the supplied syllabus

The supplied syllabus image contains two history/prelude lines, 20 numbered teaching items, and four projects. It does not label calendar weeks. This plan therefore treats the history material as an orientation module, followed by Modules 01–20 in the displayed order. That is an explicit planning inference, not a claim about the source image.

The repository should ultimately become a practical AI-engineering curriculum in which every substantive module has:

1. a canonical long-form notes file;
2. a canonical interview Q&A file;
3. an executable notebook where hands-on work materially improves learning;
4. visuals that explain rather than decorate;
5. sources, navigation, and QA evidence;
6. technically precise explanations reinforced by selective, memorable Indian-context intuition.

## Approved active target structure

The user approved proceeding but set `Training first model` as the hard stopping point, described as approximately Week 7. The active path below therefore organizes the existing learning sequence into Orientation + Weeks 01–07. It does not create or auto-complete later syllabus modules.

```text
AI_Basics/
├── README.md
├── 00_Project_Control/
├── 00-orientation-ai-history/
├── 01-tensors-and-pytorch/
├── 02-neural-networks-from-scratch/
├── 03-text-representations-to-attention/
├── 04-self-attention-from-scratch/
├── 05-transformers-end-to-end/
├── 06-modern-transformer-upgrades/
└── 07-training-first-model/
```

Each teaching folder will normally use this internal pattern, adjusted only when a file has no educational value:

```text
<module>/
├── README.md
├── <topic>-notes.md
├── <topic>-interview-qna.md
├── <topic>-lab.ipynb
└── assets/
```

The remaining supplied syllabus topics—including RNN/CNN optional classes, Hugging Face, observability, RAG, agents, fine-tuning, evaluation, multimodal systems, and projects—stay documented in `COVERAGE_MATRIX.md` but are not active build targets. They require a future explicit scope expansion.

## Canonical-content decisions proposed by the audit

| Area | Proposed canonical foundation | Material requiring careful reconciliation |
|---|---|---|
| AI history and fundamentals | `00-orientation-ai-history/ai-history-and-foundations-*` | Repair section order, nuance broad claims, add reciprocal navigation and house style. |
| Tensors and PyTorch | `01-tensors-and-pytorch/tensors-and-pytorch-*` | Preserve as the practical tensor prerequisite; fix math markup and notebook completeness. |
| Neural networks | `02-neural-networks-from-scratch/neural-networks-from-scratch-*` | Extract any unique value from misspelled root legacy note; correct notebook math and training logic. |
| Text representations | `03-text-representations-to-attention/text-representations-to-attention-*` | Canonical notes, interview guide, and clean-executed lab now own Unicode-to-position-aware inputs; the reconciled Week 03 root donors were retired. |
| Simple attention | `04-self-attention-from-scratch/self-attention-from-scratch-*` | Complete: canonical notes/Q&A/lab/visuals cover batching, masks, parity, and output projection; the complete-block handoff now lands in completed Week 05. |
| Transformers end to end | `05-transformers-end-to-end/transformers-end-to-end-*` | Complete: vanilla block/system integration, family and mask decisions, logits/decoding, exact cache reasoning/accounting, 24-question guide, and eight verified visuals; donor retired after reconciliation. |
| Modern Transformer upgrades | `06-modern-transformer-upgrades/modern-transformer-upgrades-*` | Keep as a complementary deep dive; improve cache/MHA-MQA-GQA implementation and QA within the approved depth. |
| Small-model training | `07-training-first-model/small-modern-llm-training-*` | Keep as applied training material; make runtime profiles safe and reproducible. |
| Text to attention notebook | `03-text-representations-to-attention/text-representations-to-attention-lab.ipynb` | Rebuilt as a deterministic, download-free, CPU-safe lab ending at position-aware `[B,T,D]`; the broken root donor was retired after content reconciliation. |

No legacy file will be removed merely because it appears duplicated. Unique material must first be identified, corrected, and incorporated into the selected canonical artifact. Git history is the first safety layer; a named pre-reorganization reference will be created before structural changes.

## Delivery phases

### Phase 1 — audit and design

- Inventory every file and empty directory.
- Map all existing material to the supplied syllabus.
- Identify duplication, contradictions, code failures, missing visuals, and source risks.
- Define the target structure, style contract, source policy, and QA gates.
- Stop for user approval before structural or substantive edits.

Status: complete, pending approval.

### Phase 2 — safety snapshot and structure

Approved with the scope boundary above:

- confirm the working tree remains clean apart from approved control files;
- create a named pre-reorganization Git safety reference at the audited base state;
- create the approved root `README.md` and curriculum folders;
- prepare a path-by-path migration map;
- move or rename files in small, reviewable batches;
- validate relative links after each batch.

### Phase 3 — canonicalization and repair

- Reconcile overlapping notes by evidence-backed content comparison.
- Correct technical errors before merging unique material.
- Remove source/provenance phrasing from learner-facing notes.
- Standardize names, navigation, notation, citations, and visual placement.
- Preserve superseded originals through Git and archive only under the approved policy.

### Phase 4 — notebook engineering

- Use the existing shared environment at `F:\CODES\AI_Complete\ai-env`; do not create a duplicate repository-local virtual environment.
- Repair static errors and execution-order assumptions.
- Add deterministic seeds, assertions, smoke profiles, and failure demonstrations.
- Execute notebooks from a clean kernel and retain only useful outputs.
- Record runtime, device, package versions, and QA result.

### Phase 5 — syllabus expansion

- Research and build missing modules in syllabus order.
- Prefer primary sources, official documentation, and seminal papers.
- Create original explanatory diagrams or use clearly licensed visuals with attribution.
- Add interview guides and hands-on labs where appropriate.

### Phase 6 — projects and release QA

- Build the four syllabus projects with scoped milestones and evaluation criteria.
- Run repository-wide link, notebook, source, spelling, naming, and coverage checks.
- Perform a clean-reader walkthrough from the root README.
- Report unresolved ambiguities rather than silently inventing requirements.

## Exact Week 1 implementation plan

For the approved active structure, Week 1 is **Tensors and PyTorch Foundations**; the history content remains a short orientation before it. Week 1 will be handled in this order:

1. Re-read this control directory and freeze the audited state with a named Git safety reference.
2. Create the approved root navigation and `01-tensors-and-pytorch/` structure.
3. Re-audit the existing tensor notes, interview guide, and notebook and update the coverage matrix before writing.
4. Preserve their strongest explanations while fixing math markup, navigation, shape notation, and unsupported claims.
5. Extend the lab with `view` versus `reshape`, dtype/device movement, `detach`, inference mode, assertions, fixed seeds, and meaningful outputs.
6. Add accurate visual anchors for tensor axes/shapes, broadcasting, matrix transformations, and autograd; prefer original Mermaid/notebook plots.
7. Apply the house voice: technical explanation first, high-recall intuition second, and selective desi examples such as batched kirana prices or tiffin/order axes only where the mapping is exact.
8. Strengthen the interview guide with spoken technical answers, layman's reconstructions, common traps, shape questions, and debugging follow-ups.
9. Execute the notebook from a clean kernel under the documented smoke profile; record versions, runtime, device, warnings, and results.
10. Run link, image, math, code, naming, duplication, and interview-coverage checks.
11. Update all control files and create the required meaningful Week 1 Git commit.
12. Issue the Week 1 checkpoint, then proceed to Week 2 neural networks unless a decision is required.

## Decisions needed before Phase 2

1. Confirm whether “DSA” in the modern-attention line means **DeepSeek Sparse Attention** or something else if that later topic is ever brought into scope.
2. Confirm whether the optional RNN/CNN material should be added if the active boundary is expanded.
3. Clarify the intended scope of “advanced topics” if that later module is activated.
4. Confirm whether the Devin project should be an educational local coding-agent clone if projects are activated.

These questions do not block the approved Orientation–Week 07 work because the affected topics are outside the active boundary.

## Definition of completion

A module is complete only when:

- its canonical files are unambiguous and linked from repository navigation;
- required concepts in the coverage matrix are present and technically reviewed;
- examples and equations use consistent notation and pass stated checks;
- its notebook, if present, runs top to bottom from a clean kernel under a documented profile;
- all local links and images resolve, and all external assets have adequate provenance/license records;
- interview questions test explanation, trade-offs, debugging, and implementation—not only recall;
- the module has no unresolved critical or high-severity QA item;
- `PROGRESS.md`, `CHANGELOG.md`, `SOURCES.md`, and `QA_REPORT.md` reflect the work.

Completion for the present assignment means Orientation and Weeks 01–07 meet these gates. Later syllabus topics and projects must remain visibly marked as outside the approved build scope; they are not incomplete work for this bounded pass and must not be auto-completed.
